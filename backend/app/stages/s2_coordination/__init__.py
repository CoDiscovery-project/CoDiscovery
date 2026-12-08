"""Derive intent and a traceable task contract from the query and retrieved knowledge."""
from __future__ import annotations

from ...schemas.task import SLOT_NAMES, Slot, TaskContract, ValueSource
from ..base import RunContext, Stage
from .agent import CoordinationAgent
from .defaults import DEFAULT_RULES
from .fallback import METRICS_FROM_KEYWORDS_NOTE, METRICS_FROM_KEYWORDS_RULE_ID, metrics_from_keywords, ranked_request


class CoordinationStage(Stage[TaskContract]):
    name = "stage2_coordination"

    async def run(self, ctx: RunContext) -> TaskContract:
        pre = ctx.preinjection
        out = await CoordinationAgent(ctx.deps.llm).run(
            ctx.query, pre, session_id=ctx.session_id, clarifications=ctx.clarifications,
        )
        draft = dict(out.slots)
        ranking = ranked_request(ctx.query, out.intent, draft)
        # User-provided conditions have the highest priority.
        for k, v in ctx.clarifications.items():
            draft[k] = v
        # Named dimension values differ from dimension names.
        # Treating a dimension name as a value can incorrectly reject assets with incomplete metadata.
        dim_names = {str(d).strip().casefold() for d in (draft.get("dimensions") or [])}
        out.intent.dim_terms = [t for t in out.intent.dim_terms if t.strip().casefold() not in dim_names]
        # Resolve missing metrics before applying default metric definitions.
        inferred_metrics = None
        if not draft.get("metrics"):
            if ranking:
                hint = draft.get("inferred_rank_metric")
                if hint:
                    inferred_metrics = Slot(value=[hint], source=ValueSource.INFERRED, rule_id="ranking.inferred_measure",
                                            note="The question leaves the ranking measure implicit. Verify the inferred measure against the candidates.")
            else:
                words = metrics_from_keywords(out.intent, draft)
                if words:
                    inferred_metrics = Slot(value=words, source=ValueSource.INFERRED,
                                            rule_id=METRICS_FROM_KEYWORDS_RULE_ID, note=METRICS_FROM_KEYWORDS_NOTE)
        if inferred_metrics:
            draft["metrics"] = inferred_metrics.value

        contract = TaskContract(query=ctx.query, intent=out.intent)
        if ranking:
            contract.extras["ranking"] = Slot(value=ranking, source=ValueSource.USER, rule_id="ranking.result_limit")
        for slot in SLOT_NAMES:
            value = draft.get(slot)
            if slot == "metrics" and inferred_metrics:
                contract.metrics = inferred_metrics
            elif value not in (None, [], ""):
                # Extraction preserves user provenance.
                setattr(contract, slot, Slot(value=value, source=ValueSource.USER))
            elif slot in DEFAULT_RULES:
                rule = DEFAULT_RULES[slot]
                v = rule.value(pre, draft)
                src = ValueSource.KNOWLEDGE if (slot == "caliber" and v) else ValueSource.DEFAULT_RULE
                setattr(contract, slot, Slot(value=v if v is not None else "standard", source=src, rule_id=rule.id, note=rule.note))
        return contract
