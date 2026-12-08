"""Render first-pass retrieval queries from the existing task contract."""
import json

from ..schemas.task import TaskContract
from ..services.asset_catalog import clean_query

_FOCUS = {
    "assets": "Find assets that contain the metric at the required grain.",
    "lineage": "Find fact tables and related tables for grouping and filtering. Preserve join keys and grain.",
    "caliber": "Find metric definitions, business entities and their source tables.",
    "dimension": "Resolve named dimension values to fields and ownership relationships.",
}


def role_query(contract: TaskContract, kind: str, target: str) -> str:
    intent = contract.intent
    parts = [contract.query]
    if intent and intent.query_normalized and intent.query_normalized != contract.query:
        parts.append(intent.query_normalized)
    for label, slot in (("metric", contract.metrics), ("grain", contract.grain), ("dimension", contract.dimensions),
                        ("filter", contract.filters), ("time", contract.time_range)):
        if slot.value:
            values = slot.value if isinstance(slot.value, list) else [slot.value]
            terms = [v if isinstance(v,str) else json.dumps(v, ensure_ascii=False) for v in values]
            parts.append(label + ": " + ", ".join(terms))
    if target and target not in parts:
        parts.append("Role objective: " + target)
    parts.append(_FOCUS[kind])
    return clean_query("\n".join(parts))


# Aggregate KPI families are used for discovery, not as user-specified metrics.
def refined_recall_params(contract, params):
    import re
    result = dict(params, rank_within_type=True)
    keywords = [clean_query(str(k)).strip() for k in params.get("keywords", [])]
    result["keywords"] = list(dict.fromkeys(k for k in keywords if k and k != "specified ID"))
    query = contract.query
    if (params.get("graph_comm") and re.search("professional account|advertiser|ad account|delivery account", query, re.I)
            and re.search(r"(?:advertising|delivery)\s+(metrics|data|performance|results)", query, re.I)):
        result["ad_account_discovery"] = True
        result["keywords"] = list(dict.fromkeys([*result["keywords"], "advertiser", "ad account", "spend", "impressions", "clicks", "conversions"]))
    return result


def entity_schema_query(contract):
    """Use entity filter column names when looking for a source; retain literals in the task contract."""
    import re
    filters = contract.filters.value
    metrics = contract.metrics.value
    if not isinstance(filters, list) or not isinstance(metrics,list) or not metrics:
        return None
    columns=[]
    names=[]
    for term in filters:
        match=re.fullmatch(r"\s*((?:entity|company|business|merchant|store)\s+(name|type))\s*=\s*(.+)",str(term))
        if not match:
            return None
        col,kind,value=match.groups()
        columns.append(col)
        if kind in {"name","label"}:
            literal=value.strip(" ‘“'”’\"")
            if len(literal)<2 or literal not in contract.query:
                return None
            names.append(col)
    if not names:
        return None
    measures=list(dict.fromkeys(str(m) for m in metrics if m))
    if not measures:
        return None
    dims=list(dict.fromkeys([*columns,*(str(x) for x in contract.dimensions.value or [])]))
    # Entity literals may also be present as inferred dimension names.
    literals=[re.split("=",str(f),maxsplit=1)[-1].strip(" ‘“'”’\"") for f in filters]
    dims=[x for x in dims if x not in literals]
    subject=", ".join(dims)
    if contract.time_range.value and "date" not in dims:
        subject += " and date"
    return f"Find {', '.join(measures)} by {subject}", list(dict.fromkeys([*measures, *names, *dims]))
