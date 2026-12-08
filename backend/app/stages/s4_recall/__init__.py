"""Retrieve assets through the planned roles, share evidence and retain conflicting findings."""
from __future__ import annotations

from ...services.demo_sample import compatible_sample_sources, is_sample_run
from ...requirement_tree import combination_sources
from ...asset_match import covered_dims, match_term
from ...schemas.knowledge import PreInjectionResult
from ...schemas.recall import RecallResult, RoleReport
from ..base import RunContext, Stage
from ...roles.query import entity_schema_query, refined_recall_params
from .first_round import finalize_first_round
from .merger import merge
from .repair import repair_recall
from .scheduler import run_workflow


def views_for_hub(pre: PreInjectionResult | None) -> dict:
    """Index retrieval knowledge views by consumer. Missing views use the global selection."""
    return {c: pre.view(c) for c in (pre.views if pre else {}) if c.startswith("recall.")}


class RecallStage(Stage[RecallResult]):
    name = "stage4_recall"

    async def run(self, ctx: RunContext) -> RecallResult:
        assert ctx.contract is not None and ctx.plan is not None, "recall requires contract & plan"
        knowledge = ctx.preinjection.injected if ctx.preinjection else []
        seed = None
        if ctx.plan.known_assets:
            known = await ctx.deps.bi.get(list(ctx.plan.known_assets))
            seed = RoleReport(node_id="seed", role="preinjection", candidates=[c.model_copy(update={"found_by": []}) for c in known])
        params = dict(ctx.plan.recall_params)
        variant = ctx.deps.settings.RECALL_FIRST_ROUND_VARIANT or "legacy"
        if ctx.plan.mode == "recall_and_select" and variant != "legacy":
            params["first_round_variant"] = variant
            if variant == "C" and ctx.deps.settings.RECALL_REFINED_FIRST_ROUND:
                params = refined_recall_params(ctx.contract, params)
                if ctx.deps.settings.RECALL_SCHEMA_FILTER_QUERY:
                    lookup = entity_schema_query(ctx.contract)
                    if lookup:
                        params["schema_lookup"], params["keywords"] = lookup
        reports, hub = await run_workflow(
            ctx.plan.chosen.graph, contract=ctx.contract, knowledge=knowledge, deps=ctx.deps, max_parallel=ctx.plan.max_parallel,
            seed=seed, cookie=ctx.cookie, recall_params=params, known_assets=ctx.plan.known_assets, mode=ctx.plan.mode,
            views=views_for_hub(ctx.preinjection),
        )
        result = merge(([seed] if seed else []) + reports, knowledge, board=hub.board, role_of=hub.role_of)
        result.role_reports = reports            # Seed assets do not constitute a role report.
        result.board = hub.board.snapshot()
        owners = ctx.plan.chosen.graph.requirement_owners
        for member in hub.info.values():
            member.knowledge_ids = [item.id for item in hub.knowledge_for(member.agent_id)]
        if owners is not None:
            for requirement_id, member_id in owners.items():
                hub.info[member_id].requirement_ids.append(requirement_id)
            # Check each full metric/view requirement against a single candidate.
            # A shared column name alone cannot prove the join is one-to-one.
            results = {r.node_id: r for r in reports}
            supported = {}
            assets = {a.asset_id: a for a in result.candidates}
            for task in reversed(ctx.plan.requirements):
                if task.covered:
                    supported[task.id] = set(task.asset_ids)
                    continue
                owner = owners[task.id]
                report = results.get(owner)
                evidence = set()
                if report is None or report.status != "ok":
                    note = "Assigned agent did not complete retrieval."
                elif task.kind == "leaf":
                    for asset in report.candidates + (seed.candidates if seed else []):
                        hit = match_term(task.metric, "metric", asset, knowledge)[0]
                        if not hit or hit.how == "inferred":
                            continue
                        if task.basis == "dimension" and not covered_dims(asset, [task.axis], knowledge):
                            continue
                        if task.basis == "grain" and asset.meta.grain != task.axis:
                            continue
                        evidence.add(asset.asset_id)
                    note = ("Candidate metadata: " + ", ".join(sorted(evidence)) + ". Verify time range and aggregation."
                            if evidence else "No matching metric and grouping evidence.")
                else:
                    children = [n for n in ctx.plan.requirements if n.parent == task.id]
                    evidence = combination_sources(task, [supported[n.id] for n in children], assets)
                    if not evidence and is_sample_run(ctx):
                        evidence = compatible_sample_sources(task.axis, [(n.metric, supported[n.id]) for n in children])
                    note = (task.relation + " Candidate sources: " + ", ".join(sorted(evidence)) if evidence
                            else task.relation + " Child evidence or compatible grouping keys remain unverified.")
                supported[task.id] = evidence
                hub.report_check(owner, len(evidence), int(not evidence), f"{task.label} — {note}")
        result.collab = hub.finalize()
        if "first_round_variant" in params:
            finalize_first_round(result, hub, variant, ctx.deps.settings.RECALL_SELECTION_LIMIT, ctx.plan.known_assets)
        elif ctx.plan.mode == "recall_and_select" and ctx.deps.asset_catalog is not None:
            await repair_recall(ctx, result)
        return result
