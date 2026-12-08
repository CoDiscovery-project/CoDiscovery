"""Planning parameters used with the in-memory catalog."""
from typing import Any

from ..schemas.intent import Intent

_PARAMS_BY_INTENT: dict[str, dict[str, Any]] = {
    "definition": {"asset_types": ["knowledge", "dataset", "hive_table"], "top_k": 10},
    "data_fetch": {"asset_types": ["chart", "dataset", "hive_table", "knowledge"], "top_k": 10},
    "discovery": {"asset_types": ["chart", "dataset", "hive_table", "knowledge"], "top_k": 15},
    "analysis": {"asset_types": ["chart", "dataset", "hive_table", "knowledge"], "top_k": 10},
    "other": {"asset_types": ["dataset", "hive_table", "knowledge"], "top_k": 10},
}
DOMAIN_TO_AREAS = {"commercialization": ["commercialization"], "community": ["community"], "transaction": ["transaction"],
                   "resource_cost": ["resource costs"], "overseas": ["overseas"]}
DOMAIN_EN_TO_ZH = {"commercialization": "commercialization", "community": "community", "transaction": "transaction",
                   "resource_cost": "resource costs", "overseas": "international"}
_INTENT_TYPE_TO_KB_INTENTS = {"definition": ["definition"], "data_fetch": ["data_fetch_bi"], "discovery": ["discovery"],
                              "analysis": ["attribute"], "other": ["write_sql"]}
_KB_INTENT_TOPK = {"discovery": 15, "definition": 10, "data_fetch_bi": 15, "write_sql": 10, "diagnose": 15, "attribute": 15, "interpret": 10}
_KB_TOPK_DEFAULT = 10


def resolve_kb_intents(intent: dict[str, Any]) -> list[str]:
    kb = [x.strip() for x in (intent.get("kb_intents") or []) if isinstance(x, str) and x.strip()]
    return kb or _INTENT_TYPE_TO_KB_INTENTS.get((intent.get("intent_type") or "other").lower(), ["write_sql"])


def resolve_kb_top_k(kb_intents: list[str]) -> int:
    tops = [_KB_INTENT_TOPK[i] for i in kb_intents if i in _KB_INTENT_TOPK]
    return max(tops) if tops else _KB_TOPK_DEFAULT


def intent_to_params(intent: Intent) -> dict[str, Any]:
    d = intent.model_dump()
    itype = (intent.intent_type or "other").lower()
    spec = _PARAMS_BY_INTENT.get(itype, _PARAMS_BY_INTENT["other"])
    domain = (intent.domain or "").strip()
    is_comm = domain == "commercialization"
    kb_intents = resolve_kb_intents(d) if is_comm else []
    return {
        "asset_types": list(spec["asset_types"]), "top_k": spec["top_k"], "enrich": "perm,attrs",
        "knowledge_areas": list(DOMAIN_TO_AREAS.get(domain, [])), "knowledge_subdomains": list(intent.sub_domain),
        # Definition queries can select knowledge as a primary source.
        "knowledge_context_only": itype != "definition",
        "knowledge_two_stage": is_comm, "knowledge_chunk_retrieve": True,
        "kb_intents": kb_intents, "kb_top_k": resolve_kb_top_k(kb_intents) if is_comm else 0,
        "graph_comm": is_comm, "keywords": list(intent.keywords),
        "graph_domain": DOMAIN_EN_TO_ZH.get(domain, domain), "graph_sub_domain": list(intent.sub_domain),
    }
