"""Check when multiple selected sources can be answered by one evidenced source."""
import re

from ...schemas.selection import FieldRef


def _name(value):
    return re.sub(r"[\s_`]", "", str(value)).casefold()


def _projected_field(label, fields):
    term = _name(label)
    direct = [name for name, alias in fields.items() if term in {_name(name), _name(alias)}]
    if len(direct) == 1:
        return direct[0]
    # A URL can be described as an address. The physical name must explicitly denote a URL.
    if term.endswith("address"):
        matches = [name for name, alias in fields.items()
                   if name.lower().endswith("url") and _name(alias) == term.removesuffix("address") + "url"]
        return matches[0] if len(matches) == 1 else None
    # Entity aliases sometimes include a classifier immediately before ID.
    if len(term) >= 4 and term.endswith("id"):
        matches = [n for n, a in fields.items() if _name(a) == term.removesuffix("id") + "identifier"]
        if len(matches) == 1:
            return matches[0]
    return None


def _projection(ct, assets):
    source = re.search(r"\bfrom\s+([\w.]{1,64})\s+(?:table\s+)?(?:.{0,24}?)partition", ct.query, re.I)
    if not source:
        return None
    match = re.search(r"\b(?:output|return)\s+(.+?)\s+fields?[.!]?\s*$", ct.query, re.I)
    if not match:
        return None
    names = re.split(r"\s*(?:,|\band\b)\s*", match[1])
    supported = [a for a in assets if a.asset_type == "table" and a.meta.fields]
    if len(supported) != 1 or any(a.asset_type != "table" for a in assets):
        return None
    asset = supported[0]
    p = asset.meta.partition_field
    if p not in asset.meta.fields:
        return None
    fields = {f:asset.meta.field_aliases.get(f, "") for f in asset.meta.fields}
    cols = [_projected_field(n, fields) for n in names]
    # A generic PK alias can identify the source entity when the physical key is
    # also named explicitly in the request. Never infer a key solely by table name.
    keys = [f for f,alias in fields.items() if (f in asset.meta.primary_keys or _name(alias) in {"primarykey", "primarykeyid"})
            and re.search(r"(?<![a-z0-9_])"+re.escape(f)+r"(?![a-z0-9_])", ct.query, re.I)]
    named = _name(source[1]) in _name(asset.name + " " + (asset.meta.description or ""))
    if not named and len(keys) != 1:
        return None
    if len(keys) == 1:
        for i,label in enumerate(names):
            term = _name(label)
            if not cols[i] and len(term)>2 and term.endswith("id") and _name(source[1]).endswith(term[:-2]):
                cols[i] = keys[0]
    if not all(cols):
        return None
    # Keep every other primary when a requested filter lacks a verified field or operator.
    for value in ct.filters.value or []:
        expr = re.fullmatch(r"\s*(.+?)\s*(?:IS\s+NOT\s+NULL|<>\s*''|%\s*\d+\s*=\s*\d+|=\s*\d{8})\s*", str(value), re.I)
        if not expr:
            return None
        lhs = expr[1].strip()
        if lhs not in {"partition", p} and _projected_field(lhs, fields) not in cols:
            return None
    return asset.asset_id, [(n, "dimension") for n in dict.fromkeys([p, *cols])]


def _metric_trend(ct, assets, checks):
    terms = ct.metrics.value or []
    if (len(terms) < 2 or ct.dimensions.value or ct.filters.value or ct.grain.value != "day"
            or not re.search(r"trend|trajectory", ct.query) or any(not isinstance(t,str) for t in terms)):
        return None
    datasets = [a for a in assets if a.asset_type == "dataset"]
    if len(datasets) != 1 or any(a.asset_type not in {"chart", "dataset"} for a in assets):
        return None
    aid = datasets[0].asset_id
    check = checks.get(aid)
    if not check or check.status != "available" or not check.date_field:
        return None
    if datasets[0].meta.grain in {"week","month","quarter","year"}:
        return None
    date = next((f for f in check.evidence_fields if f.name == check.date_field), None)
    if not date or date.filter_restricted or date.filter_only:
        return None
    fields = [f for f in check.evidence_fields if f.role == "metric" and not f.filter_only]
    columns = []
    for term in terms:
        matches = [f.name for f in fields if _name(term) in {_name(f.name), _name(f.alias)}]
        if len(matches) != 1:
            return None
        columns.append((matches[0], "metric"))
    return aid, [*columns, (check.date_field, "dimension")]


def coverage_proof(contract, assets, checks):
    if (len(assets) < 2 or any(a.meta.extra.get("has_perm") is False for a in assets)
            or re.search(r"join|reconcile|compare|cross-check|dashboard|chart|join key", contract.query, re.I)):
        return None
    return _metric_trend(contract, assets, checks) or _projection(contract, assets)


def consolidate(inp, result):
    primary = {d.asset_id:d for d in result.primary}
    assets = [a for a in inp.candidates if a.asset_id in primary and a.asset_id not in inp.perms]
    if len(primary) != len(assets):
        return
    proof = coverage_proof(inp.contract, assets, inp.dataset_checks)
    if not proof:
        return
    keep, columns = proof
    chosen = primary[keep]
    seen = {f.field_name for f in chosen.query_fields}
    for name, role in columns:
        if name not in seen:
            chosen.query_fields.append(FieldRef(field_name=name, role=role))
            seen.add(name)
    for aid, other in primary.items():
        if aid == keep:
            continue
        chosen.covers = list(dict.fromkeys([*chosen.covers,*other.covers]))
        alt = other.model_copy(deep=True, update={"role":"alternate","query_fields":[]})
        alt.rule_ids.append("covered_by_single_source")
        alt.reason.conclusion += ". The selected source covers the requested fields. Retained as an alternative."
        result.alternates.append(alt)
    chosen.rule_ids.append("single_source_field_coverage")
    chosen.reason.conclusion += ". Verified fields available from one source: " + ", ".join(n for n,_ in columns) + "."
    result.primary = [chosen]
    for group in result.groups:
        if group.primary in primary:
            group.primary = keep
