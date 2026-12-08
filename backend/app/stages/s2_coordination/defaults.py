"""Fill low-impact missing conditions and record the rule behind each default."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from ...schemas.knowledge import KnowledgeKind, PreInjectionResult


@dataclass(frozen=True)
class DefaultRule:
    id: str
    slot: str
    value: Callable[[PreInjectionResult | None, dict[str, Any]], Any]
    note: str


def _caliber_from_knowledge(pre, draft):
    """Prefer the retrieved metric definition; fall back to the standard definition."""
    metrics = {m.upper() for m in (draft.get("metrics") or [])}
    for it in (pre.injected if pre else []):
        if it.kind == KnowledgeKind.METRIC_DEF and it.title.upper() in metrics:
            return it.content
    return None


DEFAULT_RULES: dict[str, DefaultRule] = {
    "time_range": DefaultRule("default.time_range.last_7_days", "time_range", lambda p, d: "last_7_days", "Default to the last seven days when no time window is specified."),
    "grain": DefaultRule("default.grain.day", "grain", lambda p, d: "day", "Default to daily granularity."),
    "dimensions": DefaultRule("default.dimensions.none", "dimensions", lambda p, d: [], "Aggregate across all dimensions by default."),
    "filters": DefaultRule("default.filters.none", "filters", lambda p, d: [], "Include all rows by default."),
    "caliber": DefaultRule("default.caliber.knowledge_or_standard", "caliber", _caliber_from_knowledge, "Use the retrieved metric definition when available, otherwise use the standard definition."),
}
