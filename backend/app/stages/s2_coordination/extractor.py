"""Extract explicitly stated conditions before filling any defaults."""
from __future__ import annotations

import re
from typing import Any

from ...schemas.knowledge import KnowledgeKind, PreInjectionResult

_METRIC_TOKEN = re.compile(r"(?<![A-Za-z0-9_])[A-Z][A-Z0-9_]+(?![A-Za-z0-9_])")
_TIME_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"(?:last|past|previous)\s+(\d+)\s+days?", re.I), "last_{n}_days"),
    (re.compile(r"\byesterday\b", re.I), "yesterday"),
    (re.compile(r"\blast week\b", re.I), "last_week"),
    (re.compile(r"\blast month\b", re.I), "last_month"),
]
_GRAIN_PATTERNS = [(re.compile(r"\b(?:hourly|by hour|each hour)\b", re.I), "hour"), (re.compile(r"\b(?:daily|by day|each day)\b", re.I), "day"),
                   (re.compile(r"\b(?:weekly|by week|each week)\b", re.I), "week"), (re.compile(r"\b(?:monthly|by month|each month)\b", re.I), "month")]
_DIM_PATTERNS = [re.compile(r"\b(?:per|for each)\s+(\w+)", re.I), re.compile(r"\bby\s+(\w+)", re.I)]
_DIM_STOP = {"day", "week", "month", "hour"}


def heuristic_extract(query: str, pre: PreInjectionResult | None) -> dict[str, Any]:
    known_metrics = {i.title.upper() for i in (pre.injected if pre else []) if i.kind == KnowledgeKind.METRIC_DEF}
    metrics = list(dict.fromkeys(
        m for m in _METRIC_TOKEN.findall(query) if m in known_metrics or len(m) <= 6
    ))
    metrics += [m for m in sorted(known_metrics) if m in query.upper() and m not in metrics]

    time_range = None
    for pat, tpl in _TIME_PATTERNS:
        m = pat.search(query)
        if m:
            n = next((g for g in m.groups() if g), None)
            time_range = tpl.format(n=n) if n else tpl
            break
    grain = next((g for p, g in _GRAIN_PATTERNS if p.search(query)), None)
    dims: list[str] = []
    grouping_text = re.sub(r"\b(?:show|calculate|analyze)\b", " ", query)
    for p in _DIM_PATTERNS:
        dims += [d for d in p.findall(grouping_text) if d.casefold() not in _DIM_STOP]
    return {"metrics": metrics, "time_range": time_range, "grain": grain, "dimensions": list(dict.fromkeys(dims))}
