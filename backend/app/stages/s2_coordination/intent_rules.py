"""Rule-based intent classification used when a model response is unavailable."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ...schemas.intent import AssetRef, Intent
from ...schemas.knowledge import KnowledgeKind, PreInjectionResult
from .extractor import heuristic_extract
from .intent_validate import validate_intent
from .taxonomy import (
    ANALYSIS_TRIGGERS, COMMERCIALIZATION_STRONG_TOKENS, COMMUNITY_STRONG_TOKENS, DATA_FETCH_TRIGGERS, DEFAULT_SUB_DOMAIN,
    DEFINITION_TRIGGERS, DISCOVERY_TRIGGERS, ECOM_LIVE_TOKENS, GMV_TOKENS, INNER_LOOP_TOKENS, KB_INTENT_TRIGGERS,
    LIVE_FLOW_TOKENS, OVERSEAS_CONTEXT_TOKENS, OVERSEAS_SIGNAL_TOKENS, OVERSEAS_TRADE_TOKENS, OVERSEAS_UNIQUE_TOKENS,
    RESOURCE_COST_STRONG_TOKENS, SOCIAL_LIVE_TOKENS, SUB_DOMAIN_TRIGGERS, TRANSACTION_STRONG_TOKENS, find_hits, first_pos, has,
)

MAX_SUB_DOMAINS = 4
MAX_KEYWORDS = 12
KNOWLEDGE_DOMAIN_TOP = 5          # Limit how much retrieved knowledge influences domain inference.


@dataclass
class DomainDecision:
    domain: str | None = None
    forced_subs: list[str] = field(default_factory=list)    # Subdomains required by the rule that matched.
    rule_ids: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _overseas_range_hit(text: str) -> bool:
    return any(find_hits(text, trig) for trig in SUB_DOMAIN_TRIGGERS["overseas"].values())


def infer_domain(text: str) -> DomainDecision:
    D = DomainDecision

    rc = find_hits(text, RESOURCE_COST_STRONG_TOKENS)
    if rc:
        return D("resource_cost", [], ["domain.rule_i.resource_cost"], [f"Rule I: resource-cost terms {rc[:3]}."])

    # Cross-border commerce remains in the transaction domain.
    if has(text, "international", "cross-border", "international expansion") and has(text, *OVERSEAS_TRADE_TOKENS, "cross-border"):
        return D("transaction", ["international"], ["domain.rule_k.overseas_trade"], ["Rule K: cross-border commerce belongs to transaction, with an international subdomain."])
    if find_hits(text, OVERSEAS_UNIQUE_TOKENS) or (
        (find_hits(text, OVERSEAS_SIGNAL_TOKENS) or (has(text, "international") and has(text, *OVERSEAS_CONTEXT_TOKENS))) and _overseas_range_hit(text)
    ):
        return D("overseas", [], ["domain.rule_k.overseas"], ["Rule K: the question concerns an international audience and matches an international subdomain."])

    inner = find_hits(text, INNER_LOOP_TOKENS)
    if inner:
        return D("commercialization", ["closed-loop commerce advertising"], ["domain.rule_a.inner_loop"], [f"Rule A: closed-loop advertising terms {inner} take precedence over the commerce measure."])

    if has(text, "interactive livestream", *SOCIAL_LIVE_TOKENS):
        return D("community", [], ["domain.rule_b_c.social_live"], ["Rule B/C: interactive livestream activity belongs to community."])
    if has(text, *ECOM_LIVE_TOKENS):
        if has(text, "co-hosted stream"):
            return D("community", [], ["domain.rule_d.protected_social_live"], ["Rule D: co-hosted commerce livestreams are classified as community."])
        return D("transaction", [], ["domain.rule_d.ecom_live"], ["Rule D: commerce livestreams belong to transaction."])
    if has(text, "livestream") and has(text, *LIVE_FLOW_TOKENS):
        return D("transaction", [], ["domain.rule_e.live_flow"], ["Rule E: livestream traffic defaults to transaction without a community signal."])

    comm = find_hits(text, COMMERCIALIZATION_STRONG_TOKENS)
    if comm or has(text, "commercialization", "advertiser", "ad spend", "ad transactions"):
        return D("commercialization", [], ["domain.rule_g_h.commercialization"], [f"Rule G/H: advertising terms {comm[:3]}."])

    if has(text, "e-commerce"):
        return D("transaction", [], ["domain.rule_f.ecommerce"], ["Rule F: e-commerce queries belong to transaction."])
    if has(text, *GMV_TOKENS):
        return D("transaction", [], ["domain.dgmv.transaction"], ["A GMV measure signals a transaction query."])

    trans, comty = find_hits(text, TRANSACTION_STRONG_TOKENS), find_hits(text, COMMUNITY_STRONG_TOKENS)
    if trans or comty:
        if len(trans) != len(comty):
            dom = "transaction" if len(trans) > len(comty) else "community"
        else:                                                  # Break ties by the earliest term in the query.
            dom = "transaction" if first_pos(text, trans) <= first_pos(text, comty) else "community"
        hits = trans if dom == "transaction" else comty
        return D(dom, [], [f"domain.signals.{dom}"], [f"Domain {dom} has the strongest term match: {hits[:3]}."])

    if has(text, "gross receipts", "customer count"):
        return D("commercialization", ["product platform"], ["domain.rule_j.flow_or_customers"], ["Rule J: receipts or customer counts without other signals fall under commercialization."])
    return D()


def infer_sub_domains(text: str, domain: str, forced: list[str] | None = None) -> tuple[list[str], list[str]]:
    """Return triggered subdomains and their rule IDs, or the recognized domain's default."""
    subs: list[str] = []
    ids: list[str] = []
    for s in forced or []:
        subs.append(s)
        ids.append(f"sub_domain.forced.{s}")
    scored: list[tuple[int, int, str]] = []
    for idx, (sub, trig) in enumerate(SUB_DOMAIN_TRIGGERS[domain].items()):
        hits = find_hits(text, (*trig, sub))
        if hits:
            scored.append((-len(hits), idx, sub))
    scored.sort()
    picked = [s for _, _, s in scored]
    if len(picked) > 1 and "common" in picked:
        picked.remove("common")                    # Prefer a specific subdomain over the generic fallback.
    for s in picked:
        if s not in subs:
            subs.append(s)
            ids.append(f"sub_domain.trigger.{s}")
    if not subs:
        default = "token consumption" if domain == "resource_cost" and has(text, "token") else DEFAULT_SUB_DOMAIN[domain]
        return [default], [f"sub_domain.default.{domain}"]
    return subs[:MAX_SUB_DOMAINS], ids[:MAX_SUB_DOMAINS]


_TIME = re.compile(
    r"\b(?:last|past|previous)\s*\d+\s*(?:days?|weeks?|months?|hours?)\b"
    r"|\b\d{4}-\d{2}(?:-\d{2})?\b"
    r"|\b(?:yesterday|today|(?:last|this) (?:week|month|year)|recently)\b",
    re.I,
)
_ASSET_REF = re.compile(r"(?<!\w)(dataset|dashboard|report|chart|metric|table)/[^\s?]*\?[^\s]*?\bid=(\d+)", re.I)


def extract_time_hint(text: str) -> str | None:
    m = _TIME.search(text or "")
    return m.group(0) if m else None


def extract_asset_refs(text: str) -> list[AssetRef]:
    seen: set[tuple[str, str]] = set()
    out: list[AssetRef] = []
    for kind, aid in _ASSET_REF.findall(text or ""):
        key = (kind.lower(), aid)
        if key not in seen:
            seen.add(key)
            out.append(AssetRef(kind=key[0], id=aid))
    return out


def infer_intent_type(text: str, has_signal: bool) -> tuple[str, str | None]:
    if has(text, *DISCOVERY_TRIGGERS):
        return "discovery", None
    if has(text, *DEFINITION_TRIGGERS):
        return "definition", None
    if has(text, *ANALYSIS_TRIGGERS):
        if has(text, "forecast"):
            return "analysis", "prediction"
        if has(text, "compare"):
            return "analysis", "compare"
        if has(text, "trend", "trajectory") and not has(text, "why", "reason", "attribution", "breakdown", "break down", "decompose"):
            return "analysis", "trend"
        return "analysis", "attribution"
    if has_signal or has(text, *DATA_FETCH_TRIGGERS):
        return "data_fetch", None
    return "other", None


def infer_kb_intents(text: str) -> list[str]:
    hits = [k for k, trig in KB_INTENT_TRIGGERS.items() if has(text, *trig)]
    return hits or ["write_sql"]          # Use the SQL intent when no other retrieval intent matches.


_DOMAIN_TOKEN_SETS = (
    RESOURCE_COST_STRONG_TOKENS, COMMERCIALIZATION_STRONG_TOKENS, TRANSACTION_STRONG_TOKENS,
    COMMUNITY_STRONG_TOKENS, OVERSEAS_UNIQUE_TOKENS,
)
_KNOWLEDGE_KEYWORD_KINDS = (KnowledgeKind.METRIC_DEF, KnowledgeKind.DIMENSION, KnowledgeKind.BUSINESS_TERM)


def _dedupe(seq: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for s in seq:
        k = s.strip().lower()
        if k and k not in seen:
            seen.add(k)
            out.append(s.strip())
    return out


def _keywords(text: str, domain: str | None, subs: list[str], pre: PreInjectionResult | None, metrics: list[str], dims: list[str]) -> list[str]:
    kw = list(metrics)
    for toks in _DOMAIN_TOKEN_SETS:
        kw += find_hits(text, toks)
    if domain:
        for s in subs:
            kw += find_hits(text, SUB_DOMAIN_TRIGGERS[domain].get(s, ()))
    for it in (pre.injected if pre else []):
        if it.kind in _KNOWLEDGE_KEYWORD_KINDS and has(text, it.title):
            kw.append(it.title)
    kw += dims
    return _dedupe(kw)[:MAX_KEYWORDS]


def _knowledge_text(pre: PreInjectionResult | None) -> str:
    items = [i for i in (pre.injected if pre else []) if i.kind != KnowledgeKind.PAIR][:KNOWLEDGE_DOMAIN_TOP]
    return " ".join(f"{i.title} {i.content}" for i in items)


_TOKEN_SCOPE_WORDS = ("App", "business", "internal tool")


def rule_intent(query: str, pre: PreInjectionResult | None, *, session_id: str = "", text: str | None = None, fallback_reason: str = "") -> Intent:
    """Classify the combined input while preserving the original user question."""
    text = text if text is not None else query
    decision = infer_domain(text)
    warnings: list[str] = []
    rule_ids = list(decision.rule_ids)
    notes = list(decision.notes)

    if decision.domain is None and pre:
        kd = infer_domain(_knowledge_text(pre))
        if kd.domain:
            decision = DomainDecision(kd.domain, [], [], [])
            rule_ids.append("domain.from_knowledge")
            warnings.append(f"Retrieved knowledge suggests domain {kd.domain!r} ({'; '.join(kd.rule_ids)}). The query does not identify a domain.")

    domain = decision.domain
    subs: list[str] = []
    if domain:
        subs, sub_ids = infer_sub_domains(text, domain, decision.forced_subs)
        rule_ids += sub_ids
        if "token consumption" in subs and not has(text, *_TOKEN_SCOPE_WORDS):
            notes.append("Clarify whether token usage refers to the application or to internal tools.")

    base = heuristic_extract(text, pre)
    time_hint = extract_time_hint(text)
    has_signal = bool(domain or base["metrics"] or time_hint)
    itype, subtype = infer_intent_type(text, has_signal)
    if itype == "other":
        notes.append("No domain, metric or time window could be identified.")

    draft = {"query": query, "domain": domain, "sub_domain": subs}
    warnings = validate_intent(draft, text) + warnings
    return Intent(
        session_id=session_id, query=query, intent_type=itype, intent_sub_type=subtype,
        asset_refs=extract_asset_refs(text), domain=domain, sub_domain=subs,
        kb_intents=infer_kb_intents(text) if domain == "commercialization" else [],
        keywords=_keywords(text, domain, subs, pre, base["metrics"], base["dimensions"]), dim_terms=[],
        time_hint=time_hint, notes="; ".join(notes) or None,
        source="rule", rule_ids=rule_ids, fallback_reason=fallback_reason, warnings=warnings,
    )
