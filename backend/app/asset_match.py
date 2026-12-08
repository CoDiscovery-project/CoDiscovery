"""Match business terms to catalog fields for both retrieval and selection."""
from __future__ import annotations

from typing import Any

from .schemas.knowledge import KnowledgeItem
from .schemas.recall import CandidateAsset
from .schemas.selection import Hit


def _cf(s: Any) -> str:
    return str(s or "").strip().casefold()


def is_chart(c: CandidateAsset) -> bool:
    return c.asset_type == "chart"


def render_field(c: CandidateAsset, f: str) -> str:
    """Preserve the field alias, physical name and primary-key marker."""
    alias = c.meta.field_aliases.get(f)
    return ("★" if f in c.meta.primary_keys else "") + (f"{alias}|{f}" if alias else f)


def _syn(term: str, knowledge: list[KnowledgeItem]) -> tuple[set[str], list[str]]:
    """Return related terms and the knowledge records that justify the expansion."""
    t, syn, ids = _cf(term), set(), []
    for k in knowledge:
        names = {_cf(k.title), *(_cf(x) for x in k.terms)}
        if t in names:
            syn |= names - {t}
            ids.append(k.id)
    return syn, ids


def _field_roles_ok(c: CandidateAsset, f: str, kind: str) -> bool:
    r = c.meta.field_roles.get(f)
    return r is None or r == kind


def match_term(term: str, kind: str, c: CandidateAsset, knowledge: list[KnowledgeItem]) -> tuple[Hit | None, str | None, list[str]]:
    """Match by literal, synonym, partial match, then metadata inference. Return the field and supporting knowledge IDs."""
    t = _cf(term)
    if not t:
        return None, None, []
    if is_chart(c):
        pool = c.meta.metric_ids if kind == "metric" else c.meta.supported_dims
        loc = "metric_ids" if kind == "metric" else "supported_dims"
        for how, ok in (("exact", lambda x: _cf(x) == t), ("partial", lambda x: len(t) >= 2 and (t in _cf(x) or _cf(x) in t and len(_cf(x)) >= 2))):
            for i, x in enumerate(pool):
                if ok(x):
                    return Hit(term=term, type=kind, matched=str(x), location=f"{loc}[{i}]", how=how), None, []   # type: ignore[arg-type]
        return None, None, []
    fields = c.meta.fields
    syn, kn = _syn(term, knowledge)
    for how, ok in (
        ("exact", lambda f, a: t in {_cf(f), _cf(a)}),
        ("synonym", lambda f, a: bool(syn & {_cf(f), _cf(a)})),
        ("partial", lambda f, a: len(t) >= 2 and any(t in x or (len(x) >= 2 and x in t) for x in (_cf(f), _cf(a)) if x)),
    ):
        for i, f in enumerate(fields):
            if (how == "exact" or _field_roles_ok(c, f, kind)) and ok(f, c.meta.field_aliases.get(f)):
                return (Hit(term=term, type=kind, matched=render_field(c, f), location=f"fields[{i}]", how=how),  # type: ignore[arg-type]
                        f, kn if how == "synonym" else [])
    if not fields:                                                         # Fall back to descriptive metadata when fields are unavailable.
        for loc, text in [("name", c.name), ("description", c.meta.description or ""), *[(f"tags[{i}]", x) for i, x in enumerate(c.meta.tags)]]:
            if len(t) >= 2 and t in _cf(text):
                return Hit(term=term, type=kind, matched=str(text), location=loc, how="inferred"), None, []     # type: ignore[arg-type]
    return None, None, []


def chart_dims_unlimited(c: CandidateAsset) -> bool:
    """An empty supported-dimensions list on a chart permits every dimension."""
    return is_chart(c) and not c.meta.supported_dims


def covered_dims(c: CandidateAsset, dims: list[str], knowledge: list[KnowledgeItem]) -> list[str]:
    """Return supported dimensions in request order. Coverage requires evidence beyond metadata inference."""
    if chart_dims_unlimited(c):
        return list(dims)
    out = []
    for d in dims:
        hit, _, _ = match_term(d, "dimension", c, knowledge)
        if hit is not None and hit.how != "inferred":
            out.append(d)
    return out
