"""Query-specific evidence for dataset selection."""
from __future__ import annotations

import re

from ..errors import UpstreamError
from ..schemas.dataset_metadata import DatasetCatalog, DatasetCheck, DatasetField
from ..schemas.recall import CandidateAsset
from ..schemas.task import TaskContract


def _text(value: str) -> str:
    return re.sub(r"[^\w]+", "", value.casefold())


def inspect_candidate(candidate: CandidateAsset, catalog: DatasetCatalog | None,
                      contract: TaskContract) -> tuple[CandidateAsset, DatasetCheck]:
    filters = {str(term): [] for term in contract.filters.value or []}
    check = DatasetCheck(filter_fields=filters)
    if catalog is None:
        return candidate, check
    check.date_field = catalog.date_field
    check.rules = catalog.rules
    check.field_count = len(catalog.fields)
    if not catalog.fields:
        return candidate, check
    check.status = "available" if catalog.has_schema else "partial"
    check.partition_fields = [f.name for f in catalog.fields if f.partition]
    terms = {_text(str(t)) for t in [*(contract.metrics.value or []), *(contract.dimensions.value or [])]}
    query = _text(contract.query)
    scored = []
    conditions = {condition: _text(condition) for condition in filters}
    for f in catalog.fields:
        names = {_text(f.name), _text(f.alias)} - {""}
        default = _text(f.default_filter)
        supported = False
        for condition, target in conditions.items():
            if f.role == "dimension" and not f.filter_restricted and (
                any(len(n) > 1 and n in target for n in names) or len(default) > 1 and default in target
            ):
                check.filter_fields[condition].append(f.name)
                supported = True
        score = (bool(names & terms), supported, f.partition or f.filter_required,
                 any(len(n) > 1 and n in query for n in names), f.role == "metric")
        scored.append((score, f))
    ordered = [f for _, f in sorted(scored, key=lambda pair: pair[0], reverse=True)]
    check.evidence_fields = ordered[:24]
    enriched = candidate.model_copy(deep=True)
    meta = enriched.meta
    meta.fields = list(dict.fromkeys([*(f.name for f in ordered), *meta.fields]))
    meta.field_aliases.update({f.name:f.alias for f in ordered if f.name != f.alias})
    meta.field_roles.update({f.name:f.role for f in ordered if f.role != "unknown"})
    if not meta.partition_field and check.partition_fields:
        meta.partition_field = check.partition_fields[0]
    meta.sql_rules = list(dict.fromkeys([*meta.sql_rules, *check.rules]))
    return enriched, check


async def hydrate_datasets(candidates, checks, blocked, reader, contract, cookie):
    """Enrich a request-local list; reuse checks already made for the same contract."""
    if reader is None:
        return
    ids = {c.asset_id: int(c.asset_id[8:]) for c in candidates
           if c.asset_type == "dataset" and c.asset_id.startswith("dataset:") and c.asset_id[8:].isascii()
           and c.asset_id[8:].isdigit() and c.asset_id not in checks and c.asset_id not in blocked
           and c.meta.extra.get("has_perm") is not False}
    if ids:
        catalogs = await reader.fetch(list(ids.values()), contract.query, cookie)
        for i, candidate in enumerate(candidates):
            if candidate.asset_id in ids:
                candidates[i], checks[candidate.asset_id] = inspect_candidate(
                    candidate, catalogs.get(ids[candidate.asset_id]), contract)
