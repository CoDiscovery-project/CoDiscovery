"""Fuse ranked native and catalog results and expose a common selection budget."""
from collections import Counter, defaultdict

from ...services.normalize import merge_candidates
from ...schemas.recall import CandidateAsset, FirstRoundRecall


def rank_candidates(native: list[CandidateAsset], catalog: list[CandidateAsset], known: list[str]) -> list[CandidateAsset]:
    # Reciprocal rank fusion uses within-source ranks; the catalog does not expose comparable scores.
    assets = {}
    scores = defaultdict(float)
    first_rank = {}
    for source in (native, catalog):
        seen = set()
        for rank, asset in enumerate(source, 1):
            aid = asset.asset_id
            if aid in seen:
                continue
            seen.add(aid)
            scores[aid] += 1 / (60 + rank)
            first_rank[aid] = min(first_rank.get(aid, rank), rank)
            if aid in assets:
                denied = any(a.meta.extra.get("has_perm") is False for a in (assets[aid],asset))
                assets[aid] = merge_candidates(assets[aid],asset)
                if denied:
                    assets[aid].meta.extra["has_perm"] = False
            else:
                assets[aid] = asset
    # Each independent view votes once. Role replicas cannot add votes.
    for aid, asset in assets.items():
        for rank in asset.meta.extra.get("first_round_views", {}).values():
            scores[aid] += 1 / (60 + rank)
            first_rank[aid] = min(first_rank[aid], rank)
    pinned = set(known)
    order = sorted(assets, key=lambda a: (assets[a].meta.extra.get("has_perm") is False, a not in pinned,
                                          -scores[a], first_rank[a]))
    return [assets[a] for a in order]


def finalize_first_round(result, hub, variant, limit, known):
    original_count = len(result.candidates)
    result.candidates = rank_candidates(result.candidates, hub.catalog_candidates, known)
    result.raw_candidate_count += len(hub.catalog_candidates)
    result.dedup_removed += len(hub.catalog_candidates) + original_count - len(result.candidates)
    result.by_channel = dict(Counter("+".join(c.channels) or "unknown" for c in result.candidates))
    result.first_round = FirstRoundRecall(variant=variant, selection_limit=limit,
        selection_ids=[c.asset_id for c in result.candidates[:limit]], catalog_owner=hub.catalog_owner,
        catalog_status=hub.catalog_status, catalog_ids=[c.asset_id for c in hub.catalog_candidates])
