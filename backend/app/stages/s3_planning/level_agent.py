"""Use the model to assess individual subgoals. Deterministic aggregation assigns the task level."""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from ...errors import UpstreamError
from ...llm_client import LLMClient
from ...prompts import load_prompt
from ...schemas.knowledge import CONSUMER_PLANNER, KnowledgeItem, PreInjectionResult
from ...schemas.task import TaskContract, ValueSource
from ...schemas.workflow import GoalStatus, SubGoal
from ..s2_coordination.agent import parse_llm_json
from .levels import required_asset_types

logger = logging.getLogger(__name__)
_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")
SESSION_RULE_ID = "goal.covered.session_confirmed"


def _knowledge_text(items: list[KnowledgeItem]) -> str:
    return "\n".join(
        f"- id={i.id} [{i.kind.value}] {i.title}: {i.content}"
        f" (assets={i.asset_ids or 'none'}, consistency={i.consistency})" for i in items
    ) or "(none)"


def _goals_text(contract: TaskContract) -> str:
    from .levels import metric_names
    lines = [f"- metric: {m}" for m in metric_names(contract)]
    lines += [f"- dimension: {d}" for d in (contract.dimensions.value or [])]
    return "\n".join(lines)


def _conflicts_text(pre: PreInjectionResult | None) -> str:
    return "\n".join(f"- {d.title}({d.detail})" for d in (pre.dropped if pre else []) if d.reason == "conflict") or "(none)"


def build_prompt(contract: TaskContract, pre: PreInjectionResult | None, *, confirmed: dict[str, list[str]], require_bi: bool = False) -> str:
    """Expand template placeholders in a single pass."""
    caliber = contract.caliber.value if contract.caliber.source == ValueSource.USER and contract.caliber.value else "(unspecified)"
    values = {
        "query": contract.query,
        "intent_type": contract.intent.intent_type if contract.intent else "other",
        "caliber": str(caliber),
        "required_types": "BI asset (bi_dataset)" if required_asset_types(contract, require_bi=require_bi) else "any data source, including a BI asset or detail table",
        "goals": _goals_text(contract),
        "confirmed": json.dumps(confirmed, ensure_ascii=False) if confirmed else "(none)",
        "knowledge": _knowledge_text(pre.view(CONSUMER_PLANNER) if pre else []),
        "conflicts": _conflicts_text(pre),
    }
    return _PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), load_prompt("level"))


def _valid_assets(raw: Any, allowed: set[str]) -> list[str]:
    ids = [str(a) for a in raw] if isinstance(raw, list) else []
    return list(dict.fromkeys(a for a in ids if a in allowed))


class LevelAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def regrade(self, contract: TaskContract, pre: PreInjectionResult | None, base: list[SubGoal], *,
                      confirmed: dict[str, list[str]], require_bi: bool = False) -> list[SubGoal] | None:
        """Return subgoals in their original order, or None if model assessment is unavailable."""
        try:
            data = parse_llm_json(await self.llm.complete(prompt=build_prompt(contract, pre, confirmed=confirmed, require_bi=require_bi), json_mode=True))
        except (UpstreamError, ValueError) as e:
            logger.info("level LLM skipped: %s", e)
            return None
        raw = data.get("goals")
        if not isinstance(raw, list):
            return None
        allowed = {a for it in (pre.view(CONSUMER_PLANNER) if pre else []) for a in it.asset_ids}      # Restrict asset references to knowledge supplied to the model.
        by_key = {(str(x.get("kind")), str(x.get("name"))): x for x in raw if isinstance(x, dict)}
        out: list[SubGoal] = []
        for g in base:
            item = by_key.get((g.kind, g.name))
            out.append(self._merge(g, item, allowed))
        return out

    @staticmethod
    def _merge(g: SubGoal, item: dict[str, Any] | None, allowed: set[str]) -> SubGoal:
        if g.rule_id == SESSION_RULE_ID or item is None:        # User-confirmed assets take precedence over model output.
            return g
        try:
            status = GoalStatus(str(item.get("status")))
        except ValueError:
            return g
        assets = _valid_assets(item.get("asset_ids"), allowed)
        if g.kind == "metric" and status != GoalStatus.UNCOVERED and not assets:
            return g                                             # Covered or doubtful goals must cite an asset in the supplied knowledge.
        reason = str(item.get("reason") or "").strip() or f"Model classification: {status.value}"
        return SubGoal(kind=g.kind, name=g.name, status=status, rule_id=f"llm.goal.{status.value}", reason=reason, asset_ids=assets)
