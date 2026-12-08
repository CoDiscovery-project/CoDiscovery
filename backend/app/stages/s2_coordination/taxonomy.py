"""Domain vocabulary for the synthetic walkthrough."""
from __future__ import annotations

import re
from typing import Iterable

SUB_DOMAIN_TRIGGERS = {
    "community": {"growth": ("DAU", "MAU", "user growth"), "community overview": ("active",)},
    "transaction": {"transaction overview": ("GMV", "transaction"), "international": ("cross-border",)},
    "commercialization": {"common": ("advertising", "CTR"), "closed-loop commerce advertising": ("closed-loop advertising",), "product platform": ("customer count",)},
    "resource_cost": {"GPU resources": ("GPU",), "token consumption": ("token usage",)},
    "overseas": {"user base and retention": ("retention", "DAU")},
}
SUB_DOMAIN_ENUM = {domain: set(subs) for domain, subs in SUB_DOMAIN_TRIGGERS.items()}
DOMAIN_ENUM = set(SUB_DOMAIN_ENUM)
DEFAULT_SUB_DOMAIN = {"community": "community overview", "transaction": "transaction overview", "commercialization": "common",
                      "resource_cost": "GPU resources", "overseas": "user base and retention"}
INTENT_TYPES = ("definition", "data_fetch", "discovery", "analysis", "other")
INTENT_SUB_TYPES = ("attribution", "trend", "prediction", "compare")
KB_INTENTS = ("discovery", "definition", "data_fetch_bi", "write_sql", "diagnose", "attribute", "interpret")
COMMERCIALIZATION_STRONG_TOKENS = ("advertising", "ad spend", "CPC", "CPA")
INNER_LOOP_TOKENS = ("closed-loop advertising",)
GMV_TOKENS = ("GMV",)
TRANSACTION_STRONG_TOKENS = GMV_TOKENS + ("merchant", "transaction")
SOCIAL_LIVE_TOKENS = ("stream engagement",)
COMMUNITY_STRONG_TOKENS = ("DAU", "MAU", "active")
ECOM_LIVE_TOKENS = ("live shopping",)
LIVE_FLOW_TOKENS = ("stream views",)
RESOURCE_COST_STRONG_TOKENS = ("GPU", "token usage")
OVERSEAS_UNIQUE_TOKENS = ("translation adoption",)
OVERSEAS_SIGNAL_TOKENS = ("international edition",)
OVERSEAS_CONTEXT_TOKENS = ("signup", "retention")
OVERSEAS_TRADE_TOKENS = ("cross-border", "transaction")

KB_INTENT_TRIGGERS: dict[str, tuple[str, ...]] = {
    "discovery": ("which dataset", "where can I see", "where to see", "what data is available", "available data", "recommend a dataset", "find data", "data source", "which dashboard", "how to find"),
    "definition": ("what is", "what are", "what does it mean", "how is it calculated", "how to calculate", "how is it defined", "metric definition", "meaning", "refers to", "difference"),
    "data_fetch_bi": ("look up", "retrieve", "export", "statistics", "trajectory", "detail", "how many", "last 7 days", "last N days", "spend", "gross receipts", "trend", "ranking"),
    "write_sql": ("write SQL", "how to write SQL", "error", "optimize SQL", "create a table", "DDL", "JOIN", "partition filter", "Hive source table"),
    "diagnose": ("does not match", "overcount", "undercount", "incorrect data", "duplicate data", "unusual values", "inconsistent", "unexpected result", "incorrect number"),
    "attribute": ("why", "reason", "attribution", "contributing factors", "compare", "forecast", "decrease", "fluctuation", "fell", "rose", "breakdown"),
    "interpret": ("dashboard logic", "verify", "is it correct", "what does this metric mean", "is the number correct", "what does it represent", "is this normal"),
}

DISCOVERY_TRIGGERS = ("which dataset", "where can I see", "where to see", "which are available", "available data", "find data", "data source", "which dashboard", "recommend a dataset")
DEFINITION_TRIGGERS = ("what is", "what are", "what does it mean", "how is it calculated", "how to calculate", "how is it defined", "definition", "metric definition", "meaning", "refers to", "difference")
ANALYSIS_TRIGGERS = ("why", "reason", "attribution", "impact", "compare", "forecast", "decrease", "increase", "fell", "rose", "fluctuation", "breakdown", "break down", "decompose")
DATA_FETCH_TRIGGERS = ("look up", "get", "fetch", "how many", "trajectory", "trend", "detail", "list", "statistics", "spend", "gross receipts")


_CJK = "\u4e00-\u9fff"
_SQUASH = re.compile(rf"(?<=[{_CJK}])\s+|\s+(?=[{_CJK}])")


def squash(text: str) -> str:
    """Normalize spacing for term matching."""
    return _SQUASH.sub("", text or "")


def _contains(norm_lower: str, token: str) -> bool:
    t = squash(token).lower()
    if t.isascii():
        return re.search(rf"(?<![a-z0-9_]){re.escape(t)}(?![a-z0-9_])", norm_lower) is not None
    return t in norm_lower


def find_hits(text: str, tokens: Iterable[str]) -> list[str]:
    """Find distinct terms case-insensitively and match ASCII tokens at word boundaries."""
    norm = squash(text).lower()
    seen: set[str] = set()
    out: list[str] = []
    for tok in tokens:
        k = tok.lower()
        if k in seen:
            continue
        if _contains(norm, tok):
            seen.add(k)
            out.append(tok)
    return out


def has(text: str, *tokens: str) -> bool:
    return bool(find_hits(text, tokens))


def first_pos(text: str, tokens: Iterable[str]) -> int:
    """Find the earliest matching term to break ties between domains."""
    norm = squash(text).lower()
    pos = [norm.find(squash(t).lower()) for t in tokens]
    pos = [p for p in pos if p >= 0]
    return min(pos) if pos else 10**9


def render_taxonomy() -> str:
    lines: list[str] = []
    for domain, subs in SUB_DOMAIN_TRIGGERS.items():
        lines.append(f"### domain = `{domain}`")
        for sub, trig in subs.items():
            lines.append(f"- {sub}: {', '.join(trig)}")
        lines.append("")
    return "\n".join(lines).rstrip()


def render_signals() -> str:
    rows = {
        "transaction": TRANSACTION_STRONG_TOKENS,
        "commercialization": COMMERCIALIZATION_STRONG_TOKENS,
        "community": COMMUNITY_STRONG_TOKENS,
        "resource_cost": RESOURCE_COST_STRONG_TOKENS,
        "overseas": OVERSEAS_UNIQUE_TOKENS + OVERSEAS_SIGNAL_TOKENS,
    }
    return "\n".join(f"- {d}: {' / '.join(toks)}" for d, toks in rows.items())
