"""Extract intent and contract slots in one model call, with deterministic fallback."""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from ...json_repair import try_partial_parse
from ...errors import UpstreamError
from ...llm_client import LLMClient
from ...prompts import load_prompt
from ...schemas.intent import AssetRef, Intent
from ...schemas.knowledge import CONSUMER_COORDINATION, PreInjectionResult
from ...schemas.task import SLOT_NAMES
from .extractor import heuristic_extract
from .intent_rules import extract_asset_refs, infer_domain, infer_sub_domains, rule_intent
from .intent_validate import drop_invalid_sub_domains, normalize_intent_lists, validate_intent
from .taxonomy import DOMAIN_ENUM, INTENT_SUB_TYPES, INTENT_TYPES, KB_INTENTS, render_signals, render_taxonomy

logger = logging.getLogger(__name__)

_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")
_LIST_SLOTS = ("metrics", "dimensions", "filters")
_NO_DIM_TERMS_DOMAINS = {"resource_cost", "overseas"}      # The value catalog covers only the supported business domains.


@dataclass
class CoordinationOutput:
    intent: Intent
    slots: dict[str, Any] = field(default_factory=dict)


# ── prompt ────────────────────────────────────────────────────────────────
def format_knowledge(pre: PreInjectionResult | None) -> str:
    """Format the coordination view of the selected knowledge for the model."""
    items = pre.view(CONSUMER_COORDINATION) if pre else []
    return "\n".join(f"- [{i.kind.value}] {i.title}: {i.content}" for i in items) or "(none)"


def _flatten(v: Any) -> str:
    return " ".join(str(x) for x in v) if isinstance(v, (list, tuple, set)) else str(v)


def format_clarifications(clarifications: dict[str, Any] | None) -> str:
    return "\n".join(f"- {k}: {_flatten(v)}" for k, v in (clarifications or {}).items()) or "(none)"


def recognition_text(query: str, clarifications: dict[str, Any] | None) -> str:
    """Combine the original question with supplementary answers for classification."""
    return " ".join([query, *(_flatten(v) for v in (clarifications or {}).values())])


def build_prompt(query: str, pre: PreInjectionResult | None, session_id: str = "", clarifications: dict[str, Any] | None = None) -> str:
    """Substitute placeholders once so that inserted content remains literal."""
    values = {
        "taxonomy": render_taxonomy(), "signals": render_signals(), "session_id": session_id,
        "knowledge": format_knowledge(pre), "clarifications": format_clarifications(clarifications), "query": query,
    }
    return _PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), load_prompt("coordination"))


def parse_llm_json(raw: str) -> dict[str, Any]:
    """Parse a JSON object from the response, tolerating fences and recoverable truncation."""
    s = (raw or "").strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    try:
        data = json.loads(s)
    except json.JSONDecodeError:
        i, j = s.find("{"), s.rfind("}")
        if i < 0:
            raise ValueError("No JSON object in the model response.") from None
        try:
            data = json.loads(s[i : j + 1]) if j > i else None
        except json.JSONDecodeError:
            data = None
        if data is None:
            data = try_partial_parse(s[i:])
            if data is None:
                raise ValueError("The model response contains invalid JSON.") from None
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object from the model.")
    return data


def _strs(v: Any) -> list[str]:
    out: list[str] = []
    for x in v if isinstance(v, list) else []:
        s = str(x).strip() if isinstance(x, (str, int, float)) else ""
        if s and s not in out:
            out.append(s)
    return out


def _opt_str(v: Any) -> str | None:
    return v.strip() if isinstance(v, str) and v.strip() else None


def build_intent(raw: dict[str, Any], *, query: str, session_id: str = "", source: str = "llm", text: str | None = None,
                 fallback_reason: str = "") -> Intent:
    """Normalize model-produced intent, check enum values and fill missing subdomains."""
    text = text if text is not None else query
    d = dict(raw)
    d["query"], d["session_id"] = query, session_id            # Preserve the original request fields.
    d["domain"] = d["domain"].strip() if isinstance(d.get("domain"), str) else None
    normalize_intent_lists(d)
    warnings = validate_intent(d, text)                         # Report validation warnings before normalizing invalid values.
    rule_ids: list[str] = []

    domain = d["domain"] if d["domain"] in DOMAIN_ENUM else None
    d["domain"] = domain
    if not isinstance(d.get("sub_domain"), list):
        d["sub_domain"] = []
    d["sub_domain"] = _strs(d["sub_domain"])
    subs = drop_invalid_sub_domains(d)["sub_domain"] if domain else []
    if domain and not subs:
        subs, rule_ids = infer_sub_domains(text, domain)        # A recognized domain requires at least one subdomain.
    if not domain:
        guess = infer_domain(text).domain
        if guess:
            warnings.append(f"The query suggests {guess!r}, but the model returned no domain.")

    itype = d.get("intent_type")
    if itype not in INTENT_TYPES:
        if itype:
            warnings.append(f"Unknown intent type {itype!r}; expected one of {list(INTENT_TYPES)}. Using other.")
        itype = "other"
    stype = d.get("intent_sub_type") if itype == "analysis" and d.get("intent_sub_type") in INTENT_SUB_TYPES else None

    if domain == "commercialization":
        kb = [k for k in _strs(d.get("kb_intents")) if k in KB_INTENTS] or ["write_sql"]
    else:
        kb = []

    keywords = _strs(d.get("keywords"))
    dim_terms = [] if domain in _NO_DIM_TERMS_DOMAINS else _strs(d.get("dim_terms"))
    keywords += [t for t in dim_terms if t not in keywords]    # Dimension terms are also search keywords.

    refs = [AssetRef(kind=str(r["kind"]), id=str(r["id"])) for r in (d.get("asset_refs") or [])
            if isinstance(r, dict) and r.get("kind") not in (None, "") and r.get("id") not in (None, "")]
    refs = refs or extract_asset_refs(text)

    return Intent(
        session_id=session_id, query=query, query_normalized=_opt_str(d.get("query_normalized")),
        intent_type=itype, intent_sub_type=stype, asset_refs=refs, domain=domain, sub_domain=subs, kb_intents=kb,
        keywords=keywords, dim_terms=dim_terms, time_hint=_opt_str(d.get("time_hint")), notes=_opt_str(d.get("notes")),
        source=source, rule_ids=rule_ids, fallback_reason=fallback_reason, warnings=warnings,
    )


def llm_slots(obj: Any) -> dict[str, Any] | None:
    """Keep nonempty, recognized contract slots from the response."""
    if not isinstance(obj, dict):
        return None
    out: dict[str, Any] = {}
    for k in SLOT_NAMES:
        v = obj.get(k)
        if k in _LIST_SLOTS:
            v = [v] if isinstance(v, str) and v.strip() else v
            v = _strs(v) if isinstance(v, list) else []
        else:
            v = _opt_str(v)
        if v not in (None, [], ""):
            out[k] = v
    hint = _opt_str(obj.get("inferred_rank_metric"))
    if hint:
        out["inferred_rank_metric"] = hint
    return out


def _intent_obj(data: dict[str, Any]) -> dict[str, Any] | None:
    if isinstance(data.get("intent"), dict):
        return data["intent"]
    return data if {"domain", "intent_type"} & set(data) else None       # Accept responses that omit the outer intent object.


# ── agent ─────────────────────────────────────────────────────────────────
class CoordinationAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def run(self, query: str, pre: PreInjectionResult | None, *, session_id: str = "",
                  clarifications: dict[str, Any] | None = None) -> CoordinationOutput:
        text = recognition_text(query, clarifications)
        try:
            raw = await self.llm.complete(prompt=build_prompt(query, pre, session_id, clarifications), json_mode=True)
            data = parse_llm_json(raw)
            intent_raw = _intent_obj(data)
            if intent_raw is None:
                raise ValueError("Missing intent object in the model response.")
            intent = build_intent(intent_raw, query=query, session_id=session_id, source="llm", text=text)
            slots = llm_slots(data.get("slots"))
            return CoordinationOutput(intent, slots if slots is not None else heuristic_extract(query, pre))
        except (UpstreamError, ValueError) as e:
            reason = str(e)
        logger.info("coordination LLM fallback to rules: %s", reason)
        return CoordinationOutput(
            rule_intent(query, pre, session_id=session_id, text=text, fallback_reason=reason), heuristic_extract(query, pre),
        )
