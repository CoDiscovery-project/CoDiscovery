"""Use intent keywords as fallback retrieval terms after excluding dimensions."""
from __future__ import annotations

import re
from typing import Any

from ...schemas.intent import Intent

METRICS_FROM_KEYWORDS_RULE_ID = "fallback.metrics.from_keywords"
METRICS_FROM_KEYWORDS_NOTE = "No metric found. Using intent keywords after excluding dimension terms."


def metrics_from_keywords(intent: Intent | None, draft: dict[str, Any]) -> list[str]:
    if intent is None:
        return []
    dims = {str(d).strip().lower() for d in (draft.get("dimensions") or [])}
    dims |= {t.strip().lower() for t in intent.dim_terms}
    out: list[str] = []
    for kw in intent.keywords:
        k = kw.strip()
        if k and k.lower() not in dims and k not in out:
            out.append(k)
    return out


# Preserve time windows and named measures while detecting result limits.
_RANK_LIMIT = re.compile(
    r"(?<![a-z0-9_])(?:top|bottom)\s*[1-9]\d*(?![a-z0-9_]|\s*(?:share|contribution|concentration))"
    r"|\bfirst\s+[1-9]\d*\s+(?:entries|items|places)\b", re.I,
)


def ranked_request(query: str, intent: Intent, draft: dict[str, Any]) -> str | None:
    """Move ranking operators and explicitly scoped scene terms out of metric groups."""
    limits = list(dict.fromkeys(m.group() for m in _RANK_LIMIT.finditer(query)))
    if not limits:
        return None
    metrics = draft.get("metrics") or []
    terms = [*metrics, *intent.keywords, *intent.dim_terms]
    scenes = {t.removesuffix(" segment") for t in terms if t.removesuffix(" segment") and t.removesuffix(" segment") + " segment" in query}
    scenes.update(re.findall(r"\bin (?:the )?([\w/-]{1,18}) segment\b", query))
    filters = list(draft.get("filters") or [])
    for scene in sorted(scenes):
        if not any(scene != other and other.endswith(scene) for other in scenes) and not any(scene in f for f in filters):
            filters.append("segment=" + scene)
    draft["filters"] = filters
    excluded = {"top", "bottom"}
    for term in (*intent.dim_terms, *(draft.get("dimensions") or [])):
        excluded.add(term.casefold())
    for scene in scenes:
        excluded.update((scene.casefold(), (scene + " segment").casefold()))

    def is_measure(term: str) -> bool:
        return bool(term) and term.casefold() not in excluded and not _RANK_LIMIT.fullmatch(term)

    draft["metrics"] = [m for m in metrics if is_measure(m)]
    hint = draft.get("inferred_rank_metric")
    if hint and not is_measure(hint):
        draft.pop("inferred_rank_metric")
    # A scene already recorded as a filter must not become an unresolved dictionary lookup at stage 5.
    intent.dim_terms = [t for t in intent.dim_terms if t.removesuffix(" segment") not in scenes]
    return ", ".join(limits)
