"""Built-in retrieval roles and their metric, channel and verification capabilities."""
from __future__ import annotations

import asyncio
from typing import Any, Awaitable

from ..collab.hub import CollabHub, Resolution
from ..schemas.collab import EvidenceCard, Need
from ..schemas.recall import CandidateAsset, Evidence, EvidenceKind, RoleReport
from .base import Role, RoleContext, RoleSpec, new_evidence_id
from .checks import gather_candidates, inline_checks
from .llm_agent import annotate_results, plan_queries
from .retrieve import fetch_assets, fetch_caliber, fetch_dimension, fetch_lineage, make_need

CH_BI, CH_GRAPH, CH_KNOWLEDGE, CH_DIM = "bi", "graph", "knowledge", "dim_value"
GRID_CHANNELS = (CH_BI, CH_GRAPH, CH_KNOWLEDGE)       # Channels in the metric-by-channel coverage grid.


def _metrics_of(rc: RoleContext) -> list[str]:
    return list(rc.node.targets) or [str(m) for m in (rc.contract.metrics.value or [])] or [rc.contract.query]


async def _all(coros) -> list[Any]:
    """Wait for every concurrent task before propagating the first failure."""
    res = await asyncio.gather(*coros, return_exceptions=True)
    for r in res:
        if isinstance(r, BaseException):
            raise r
    return list(res)


async def discover(role: Role, rc: RoleContext, kinds: tuple[str, ...]) -> RoleReport:
    """Probe the assigned metric-channel pairs and optionally assess or refine the results."""
    hub, me = rc.hub, role.agent_id
    metrics = _metrics_of(rc)
    if rc.mode == "select_only":                       # At level one, verify known assets and definitions without full retrieval.
        kinds = tuple(k for k in kinds if k == "caliber")
    plans = await plan_queries(hub, role.spec, metrics, kinds) if kinds else {}

    def need_for(kind: str, m: str):
        n = make_need(hub, kind, m)
        plan = plans.get(m)
        if plan is not None:
            if plan.query:
                n = n.model_copy(update={"query": plan.query})
            if plan.limit is not None:                        # A model can override the default result count.
                n = n.model_copy(update={"limit": plan.limit})
            if plan.angles:
                hub.angles.setdefault(n.key, list(plan.angles))
        hub.needs.setdefault(n.key, n)
        if n.limit:
            hub.limits.setdefault(n.key, n.limit)
        return n

    async def one(kind: str, m: str) -> Resolution:
        n = need_for(kind, m)
        return await hub.obtain(n, me, me, lambda: role.produce(n, hub, me))

    async def per_metric(m: str) -> list[Resolution]:
        out: list[Resolution] = []
        rest = list(kinds)
        if "assets" in kinds and len(kinds) > 1:           # Retrieve BI evidence before starting the channels that use it.
            out.append(await one("assets", m))
            rest.remove("assets")
        return out + await _all(one(k, m) for k in rest)

    resolutions = [r for group in await _all(per_metric(m) for m in metrics) for r in group] if kinds else []
    own = [r.card for r in resolutions if r.how == "own" and r.card is not None and not r.card.empty]
    res = await annotate_results(hub, me, role.spec, own)
    for card in res.all_irrelevant:
        await hub.retry_other_angle(make_need(hub, card.kind, card.subject), me)
    for _ in range(0 if hub.first_round_variant else max(0, hub.settings.RECALL_MAX_SUPPLEMENTS)):     # Increase the limit until there is sufficient coverage, no new result or no remaining budget.
        if not res.more or not hub.llm.has_budget:
            break
        updated = [c for c in await _all(
            hub.supplement(key, me, limit, q, lambda n, role=role: role.produce(n, hub, me)) for key, (limit, q) in res.more.items()) if c is not None]
        if not updated:
            break
        res = await annotate_results(hub, me, role.spec, updated)
        for card in res.all_irrelevant:
            await hub.retry_other_angle(make_need(hub, card.kind, card.subject), me)
    rep = _report_from(role, rc, resolutions)
    rep.evidences += await inline_checks(role, rc, metrics)          # Check freshness, grouping and corroboration as the role retrieves assets.
    return rep


def hub_role(rc: RoleContext, agent_id: str) -> str:
    return rc.hub.role_of(agent_id)


def _report_from(role: Role, rc: RoleContext, resolutions: list[Resolution]) -> RoleReport:
    """Compile evidence into a role report and preserve the authorship of reused cards."""
    board = rc.hub.board
    cands: dict[str, CandidateAsset] = {}
    evs: dict[str, Evidence] = {}
    asks, replies = [], []
    for res in resolutions:
        if res.card is not None:
            for a in board.assets_of(res.card):
                cands.setdefault(a.asset_id, a.model_copy(update={"found_by": [hub_role(rc, res.card.author)]}, deep=True))
            for e in board.evidences_of(res.card):
                evs.setdefault(e.id, e)
        if res.record is not None and res.record.ask is not None:
            asks.append(res.record.ask)
            replies += res.record.replies
    return role._report(rc, candidates=list(cands.values()), evidences=list(evs.values()), asks=asks, replies=replies)


class BIAssetDiscovery(Role):
    spec = RoleSpec(
        "bi_asset_discovery", "BI asset discovery: search certified dashboards, datasets and metric tables for candidate assets.",
        phase="recall", channels=frozenset({CH_BI}), dims=frozenset({"metric_match", "grain_fit", "freshness"}), max_concurrency=3,
        serves=frozenset({"assets"}), asset_types=frozenset({"dataset", "chart", "dashboard"}),
        keywords=("asset", "dashboard", "dataset", "chart", "metric layer", "certified", "supports"),
    )

    async def produce(self, need: Need, hub: CollabHub, who: str) -> EvidenceCard | None:
        return await fetch_assets(hub, self.agent_id, need.subject, need.hint_assets, need.query or None, need.limit or None) if need.kind == "assets" else None

    async def run(self, rc: RoleContext) -> RoleReport:
        return await discover(self, rc, ("assets",))


class LineageDiscovery(Role):
    spec = RoleSpec(
        "lineage_discovery", "Lineage discovery: follow table and field relationships to find assets whose names differ from the query.",
        phase="recall", channels=frozenset({CH_GRAPH}), dims=frozenset({"metric_match", "dim_coverage"}), max_concurrency=2,
        serves=frozenset({"lineage"}), asset_types=frozenset({"table", "dataset"}),
        keywords=("lineage", "related", "detail table", "field", "upstream", "downstream", "graph", "naming"),
    )

    async def produce(self, need: Need, hub: CollabHub, who: str) -> EvidenceCard | None:
        return await fetch_lineage(hub, self.agent_id, need.subject, who, need.hint_assets, need.query or None, need.limit or None) if need.kind == "lineage" else None

    async def run(self, rc: RoleContext) -> RoleReport:
        return await discover(self, rc, ("lineage",))


class CaliberLookup(Role):
    spec = RoleSpec(
        "caliber_lookup", "Definition lookup: retrieve metric definitions, business terms and usage constraints for selection.",
        phase="recall", channels=frozenset({CH_KNOWLEDGE}), dims=frozenset({"caliber"}), max_concurrency=3,
        serves=frozenset({"caliber"}), asset_types=frozenset({"knowledge"}),
        keywords=("metric definition", "definition", "constraint", "term", "metric definition", "documentation"),
    )

    async def produce(self, need: Need, hub: CollabHub, who: str) -> EvidenceCard | None:
        return await fetch_caliber(hub, self.agent_id, need, who) if need.kind == "caliber" else None

    async def run(self, rc: RoleContext) -> RoleReport:
        return await discover(self, rc, ("caliber",))


class OmniDiscovery(Role):
    """Search BI, lineage and definitions sequentially for all assigned metrics."""

    spec = RoleSpec(
        "omni_discovery", "Multichannel discovery: search BI, lineage and definitions in sequence.",
        phase="recall", channels=frozenset(GRID_CHANNELS), dims=frozenset({"metric_match", "caliber", "grain_fit", "freshness", "dim_coverage"}), max_concurrency=2,
        serves=frozenset({"assets", "lineage", "caliber"}), asset_types=frozenset({"dataset", "chart", "dashboard", "table", "knowledge"}),
        keywords=("asset", "lineage", "metric definition", "all channels"),
    )

    async def produce(self, need: Need, hub: CollabHub, who: str) -> EvidenceCard | None:
        n = self.agent_id
        if need.kind == "assets":
            return await fetch_assets(hub, n, need.subject, need.hint_assets, need.query or None, need.limit or None)
        if need.kind == "lineage":
            return await fetch_lineage(hub, n, need.subject, who, need.hint_assets, need.query or None, need.limit or None)
        if need.kind == "caliber":
            return await fetch_caliber(hub, n, need, who)
        return None

    async def run(self, rc: RoleContext) -> RoleReport:
        return await discover(self, rc, ("assets", "lineage", "caliber"))


class DimValueResolver(Role):
    spec = RoleSpec(
        "dim_value_resolver", "Dimension value resolution: map named brands, merchants and categories to fields for retrieval.",
        phase="recall", channels=frozenset({CH_DIM}), dims=frozenset({"dim_coverage"}), max_concurrency=2,
        serves=frozenset({"dimension"}), asset_types=frozenset({"dataset", "table"}), domains=frozenset({"transaction", "community", "commercialization"}),
        keywords=("dimension", "dimension value", "value", "field", "brand", "merchant", "category"),
    )

    async def produce(self, need: Need, hub: CollabHub, who: str) -> EvidenceCard | None:
        return await fetch_dimension(hub, self.agent_id, need.subject) if need.kind == "dimension" else None

    async def run(self, rc: RoleContext) -> RoleReport:
        hub, n = rc.hub, self.agent_id
        terms = list(rc.contract.intent.dim_terms) if rc.contract.intent else []
        out = await _all(hub.obtain(make_need(hub, "dimension", t), n, rc.node.id, lambda t=t: fetch_dimension(hub, n, t)) for t in terms)
        return _report_from(self, rc, out)
