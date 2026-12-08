"""Select primary assets per metric and explain alternate and discarded candidates."""
from __future__ import annotations

import re

from ...schemas.task import TaskContract, Slot, ValueSource

from ...schemas.knowledge import CONSUMER_SELECTION, KnowledgeItem, KnowledgeKind, KnowledgeOrigin
from ...schemas.selection import SelectionResult
from ...services.hive_schema import hydrate_tables
from ...services.dataset_metadata import hydrate_datasets
from ...structured_log import log_event
from ..base import RunContext, Stage
from .agent import SelectionAgent
from .coverage import consolidate
from .ad_sources import account_overview, select_ad_sources
from .rules import DimRef, SelectionInput, rule_select


def lookup_contract(ct: TaskContract) -> TaskContract | None:
    if ct.metrics.rule_id != "fallback.metrics.from_keywords" or not ct.dimensions.value or ct.dimensions.source != ValueSource.USER:
        return None
    if not re.search(r"ownership|belongs to|category|attribute|classification", ct.query) or re.search(r"rank|top\s*\d|count|amount|trend|average|coverage|share|how many",ct.query,re.I):
        return None
    slot=Slot(value=[],source=ValueSource.INFERRED,rule_id="lookup.requested_attributes",
              note="The query requests entity attributes. Treat the entity name as a lookup term.")
    return ct.model_copy(update={"metrics":slot})


def build_input(ctx: RunContext) -> SelectionInput:
    """Assemble selection inputs from the contract, retrieved candidates, knowledge and permissions."""
    rec = ctx.recall
    knowledge = [k for k in (ctx.preinjection.view(CONSUMER_SELECTION) if ctx.preinjection else []) if k.kind != KnowledgeKind.PAIR]   # Exclude pair summaries even when the consumer falls back to the full selection.
    refs: list[DimRef] = []
    for card in rec.cards:
        for ent in card.entities:                    # Related metrics and dimensions can support synonym matching.
            knowledge.append(KnowledgeItem(id=f"entity:{ent.kind}:{ent.name}", kind=KnowledgeKind.DIMENSION if ent.kind == "dimension" else KnowledgeKind.METRIC_DEF,
                                           title=ent.name, content=ent.name, origin=KnowledgeOrigin.RETRIEVAL, asset_ids=ent.asset_ids))
        if card.kind == "dimension":                 # Map named dimension values to catalog fields.
            refs += [DimRef(term=card.subject, field=ent.name) for ent in card.entities if ent.kind == "dimension"]
    candidates = list(rec.candidates)
    if rec.first_round is not None:
        selected = set(rec.first_round.selection_ids)
        candidates = [c for c in candidates if c.asset_id in selected]
    return SelectionInput(contract=ctx.contract, candidates=candidates, knowledge=knowledge, dim_refs=refs,
                          evidences=list(rec.evidences), conflicts=list(rec.conflicts))


class SelectionStage(Stage[SelectionResult]):
    name = "stage5_selection"

    async def run(self, ctx: RunContext) -> SelectionResult:
        assert ctx.contract is not None and ctx.recall is not None, "selection requires contract & recall"
        inp = build_input(ctx)
        inp.allow_derived_measure = ctx.deps.settings.SELECTION_DERIVED_MEASURE_ENABLED
        for c in inp.candidates:                     # Keep inaccessible candidates as alternatives requiring permission.
            ok, reason = await ctx.deps.permission.check(ctx.user_id, c)
            if c.meta.extra.get("has_perm") is False:
                ok, reason = False, "upstream permission denied"
            if not ok:
                inp.perms[c.asset_id] = (False, reason)
        inp.dataset_checks.update(ctx.recall.dataset_checks)
        await hydrate_datasets(inp.candidates, inp.dataset_checks, inp.perms, ctx.deps.dataset_metadata, ctx.contract, ctx.cookie)
        lookup = lookup_contract(inp.contract) if ctx.deps.settings.SELECTION_ATTRIBUTE_LOOKUP else None
        if lookup:
            inp.contract = lookup
        focus = ctx.deps.settings.SELECTION_ACCOUNT_KPI_REVIEW and account_overview(inp)
        reader = ctx.deps.account_kpi_schema if (focus or lookup) and ctx.deps.account_kpi_schema else ctx.deps.hive_schema
        await hydrate_tables(inp.candidates, inp.perms, reader, ctx.query, ctx.cookie)
        res = await select_ad_sources(inp, ctx.deps.llm) if focus else None
        if res is None:
            res = await SelectionAgent(ctx.deps.llm).run(inp)
        if ctx.deps.settings.SELECTION_SINGLE_SOURCE_COVERAGE:
            consolidate(inp, res)
        res.dataset_checks = inp.dataset_checks
        log_event("s5.selected", primary=[d.asset_id for d in res.primary], alternates=len(res.alternates), discarded=len(res.discarded), mode=res.mode)
        return res
