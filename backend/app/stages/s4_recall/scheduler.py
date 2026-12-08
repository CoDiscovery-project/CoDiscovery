"""Start each node as soon as its predecessors finish. Bound concurrency and isolate role failures."""
from __future__ import annotations

import asyncio
import time

from ...collab.hub import CollabHub, build_hub
from ...deps import Deps
from ...errors import UpstreamError
from ...roles import Role, RoleContext, build_agents
from ...schemas.knowledge import KnowledgeItem
from ...schemas.recall import RoleReport
from ...schemas.task import TaskContract
from ...schemas.workflow import WorkflowGraph
from ...structured_log import log_event


async def _run_node(role: Role, rc: RoleContext, timeout: float) -> RoleReport:
    t0 = time.perf_counter()
    try:
        rep = await asyncio.wait_for(role.run(rc), timeout=timeout)
    except asyncio.TimeoutError:
        rep = RoleReport(node_id=rc.node.id, role=role.spec.name, status="timeout", error=f">{timeout}s")
    except Exception as e:  # noqa: BLE001 - Isolate individual role failures.
        rep = RoleReport(node_id=rc.node.id, role=role.spec.name, status="failed", error=str(e))
    rep.elapsed_ms = int((time.perf_counter() - t0) * 1000)
    log_event("s4_recall.role_done", role=rep.role, status=rep.status, n=len(rep.candidates), elapsed_ms=rep.elapsed_ms)
    return rep


async def run_workflow(
    graph: WorkflowGraph, *, contract: TaskContract, knowledge: list[KnowledgeItem], deps: Deps, max_parallel: int,
    seed: RoleReport | None = None, cookie: str | None = None, recall_params: dict | None = None, known_assets: list[str] | None = None,
    mode: str = "recall_and_select", views: dict[str, list[KnowledgeItem]] | None = None,
) -> tuple[list[RoleReport], CollabHub]:
    """Execute graph nodes using known assets and role-specific knowledge views when available."""
    agents = build_agents(graph.nodes)        # Each workflow node receives its own agent instance.
    hub = build_hub(agents, deps, contract=contract, knowledge=knowledge, cookie=cookie, recall_params=recall_params or {}, known_assets=known_assets, views=views)
    if not graph.nodes:
        return [], hub
    graph.layers()                           # Check graph integrity before creating tasks to avoid deadlocks.
    nodes = {n.id: n for n in graph.nodes}
    reports: dict[str, RoleReport] = {}
    done = {nid: asyncio.Event() for nid in nodes}
    sem = asyncio.Semaphore(max_parallel)

    async def run_node(nid: str) -> None:
        try:
            preds = [p for p in graph.predecessors(nid) if p in nodes]
            for p in preds:                              # Wait only for this node's predecessors.
                await done[p].wait()
            node = nodes[nid]
            rc = RoleContext(
                node=node, contract=contract, knowledge=knowledge, hub=hub,
                upstream=({"seed": seed} if seed else {}) | {p: reports[p] for p in preds if p in reports}, mode=mode,
            )
            if node.phase == "select":           # Pass upstream candidates to the selection node.
                for p in preds:
                    if p in reports:
                        hub.deliver(p, nid, len(reports[p].candidates))
            async with sem:
                rep = await _run_node(agents[nid], rc, deps.settings.RECALL_ROLE_TIMEOUT_SEC)
            reports[nid] = rep
            if nid in hub.info:
                hub.info[nid].status = rep.status
        finally:
            done[nid].set()                              # Release dependent nodes even if this task failed.

    async def initial_catalog():
        if hub.first_round_variant != "C" or deps.asset_catalog is None:
            return
        intent = contract.intent
        if intent and intent.intent_type == "definition":
            return
        owner = next((n for n in graph.nodes if n.phase == "recall" and "assets" in agents[n.id].spec.serves), None)
        if owner is None:
            return
        hub.catalog_owner = owner.id
        query = (intent.query_normalized if intent else None) or contract.query
        terms = list(intent.keywords) if intent else []
        for slot in (contract.metrics, contract.dimensions, contract.filters):
            if slot.value:
                values = slot.value if isinstance(slot.value, list) else [slot.value]
                terms.extend(str(v) for v in values)
        if (recall_params or {}).get("schema_lookup"):
            query = recall_params["schema_lookup"]
            terms = recall_params["keywords"]
        if (recall_params or {}).get("ad_account_discovery"):
            query = "Daily advertiser account transactions, spend statistics and advertising revenue reports"
            terms = ["advertiser","ad revenue","account transactions","spend","day"]
        try:
            hub.catalog_candidates = await deps.asset_catalog.search(query, keywords=list(dict.fromkeys(terms)), cookie=cookie)
            hub.catalog_status = "ok"
            for asset in hub.catalog_candidates:
                asset.found_by = list(dict.fromkeys([*asset.found_by, owner.role]))
        except UpstreamError:
            hub.catalog_status = "unavailable"

    await asyncio.gather(initial_catalog(), *(run_node(n.id) for n in graph.nodes))
    hub.finalize()
    return [reports[n.id] for n in graph.nodes], hub
