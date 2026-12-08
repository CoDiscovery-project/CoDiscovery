"""Resolve chart lineage, then search the asset catalog once for uncovered requirements."""
from collections import Counter
import logging

from ...asset_match import match_term
from ...errors import UpstreamError
from ...schemas.recall import AssetMeta, CandidateAsset, RecallResult
from ...services.dataset_metadata import hydrate_datasets
from ...services.normalize import merge_candidates
from ..base import RunContext

logger = logging.getLogger(__name__)


def _gaps(ctx, result, blocked):
    contract = ctx.contract
    terms = [("metric", str(t)) for t in contract.metrics.value or []]
    terms += [("dimension", str(t)) for t in contract.dimensions.value or []]
    conditions = [str(t) for t in contract.filters.value or [] if not str(t).startswith("result limit=")]
    required = list(dict.fromkeys([t for _, t in terms] + conditions))
    if contract.time_range.value:
        required.append("date field")
    if not required:
        return ["Missing verifiable retrieval constraints"]
    knowledge = ctx.preinjection.injected if ctx.preinjection else []
    best = required
    for c in result.candidates:
        if c.asset_id in blocked or c.meta.extra.get("has_perm") is False:
            continue
        if c.asset_type == "chart" and c.meta.is_strict is not True:
            continue
        supported = set()
        for kind, term in terms:
            hit, _, _ = match_term(term, kind, c, knowledge)
            if hit is not None and hit.how != "inferred":
                supported.add(term)
        check = result.dataset_checks.get(c.asset_id)
        if check:
            supported.update(f for f in conditions if check.filter_fields.get(f))
        if c.meta.partition_field or (check and check.date_field):
            supported.add("date field")
        missing = [t for t in required if t not in supported]
        if not missing:
            return []
        if len(missing) < len(best):
            best = missing
    return best


async def _parents(ctx, result, blocked):
    sources = {}
    seen = {c.asset_id for c in result.candidates}
    for chart in result.candidates:
        if chart.asset_type != "chart" or chart.asset_id in blocked:
            continue
        key = str(chart.meta.extra.get("dataset_id") or "")
        if key.isascii() and key.isdigit() and f"dataset:{key}" not in seen:
            sources.setdefault(int(key), []).append(chart.asset_id)
    if not sources:
        return []
    try:
        grants = await ctx.deps.asset_catalog.parent_permissions(list(sources), cookie=ctx.cookie)
    except UpstreamError:
        grants = {}
    parents = []
    for key, charts in sources.items():
        aid = f"dataset:{key}"
        if grants.get(key) is True:
            parents.append(CandidateAsset(asset_id=aid, name=aid, asset_type="dataset",
                                         meta=AssetMeta(extra={"source": "chart_parent", "via_charts": charts, "has_perm": True}),
                                         channels=["chart_parent"], found_by=["chart_parent"]))
        elif grants.get(key) is False:
            result.supplement.denied_ids.append(aid)
        else:
            result.supplement.unverified_parent_ids.append(aid)
    return parents


async def repair_recall(ctx: RunContext, result: RecallResult) -> None:
    catalog = ctx.deps.asset_catalog
    blocked = set()
    for c in result.candidates:
        ok, _ = await ctx.deps.permission.check(ctx.user_id, c)
        if not ok or c.meta.extra.get("has_perm") is False:
            blocked.add(c.asset_id)
    async def hydrate(candidates):
        await hydrate_datasets(candidates, result.dataset_checks, blocked, ctx.deps.dataset_metadata, ctx.contract, ctx.cookie)

    await hydrate(result.candidates)
    gaps = _gaps(ctx, result, blocked)
    if not gaps:
        return
    parents = await _parents(ctx, result, blocked)
    allowed = []
    for c in parents:
        ok, _ = await ctx.deps.permission.check(ctx.user_id, c)
        if ok:
            allowed.append(c)
        else:
            result.supplement.denied_ids.append(c.asset_id)
    if allowed:
        await hydrate(allowed)
        result.candidates.extend(allowed)
        result.supplement.added_ids.extend(c.asset_id for c in allowed)
        result.raw_candidate_count += len(allowed)
        gaps = _gaps(ctx, result, blocked)
    result.supplement.gaps = gaps
    if gaps:
        intent = ctx.contract.intent
        query = (intent.query_normalized if intent else None) or ctx.contract.query
        keywords = list(dict.fromkeys([*(intent.keywords if intent else []), *gaps]))
        try:
            recalled = await catalog.search(query, keywords=keywords, cookie=ctx.cookie)
            result.supplement.status = "queried"
        except UpstreamError as exc:
            logger.warning("asset catalog unavailable: %s", exc)
            recalled = []
            result.supplement.status = "unavailable"
        pool = {c.asset_id: c for c in result.candidates}
        denied = blocked.union(result.supplement.denied_ids)
        for c in recalled:
            if c.asset_id in denied:
                continue
            if c.asset_id in pool:
                pool[c.asset_id] = merge_candidates(pool[c.asset_id], c)
                result.dedup_removed += 1
            else:
                pool[c.asset_id] = c
                result.supplement.added_ids.append(c.asset_id)
            result.raw_candidate_count += 1
        result.candidates = list(pool.values())
    result.by_channel = dict(Counter("+".join(c.channels) or "unknown" for c in result.candidates))
