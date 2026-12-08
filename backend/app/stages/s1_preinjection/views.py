"""Project the global knowledge selection into views for downstream consumers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from ...schemas.knowledge import (
    CONSUMER_CHECKS, CONSUMER_COORDINATION, CONSUMER_PLANNER, CONSUMER_SELECTION, DroppedKnowledge, KnowledgeItem, KnowledgeKind,
    KnowledgeView, recall_consumer,
)

K = KnowledgeKind


@dataclass(frozen=True)
class KnowledgeProfile:
    """Describe the knowledge types, weights and limits for a consumer."""

    consumer: str
    kinds: Mapping[KnowledgeKind, float]
    topk: int | None = None
    token_budget: int | None = None

    def __post_init__(self) -> None:
        if any(w <= 0 for w in self.kinds.values()):
            raise ValueError(f"profile {self.consumer}: kind weights must be > 0")


def _profile(consumer: str, kinds: dict[KnowledgeKind, float], **kw) -> tuple[str, KnowledgeProfile]:
    return consumer, KnowledgeProfile(consumer, kinds, **kw)


# Weights express preferences; the allowed kinds set hard limits.
DEFAULT_PROFILES: dict[str, KnowledgeProfile] = dict([
    # Prefer definitions, terms and dimensions during coordination.
    _profile(CONSUMER_COORDINATION, {K.METRIC_DEF: 1.0, K.BUSINESS_TERM: 1.0, K.DIMENSION: 0.9, K.ASSET_META: 0.6, K.PAIR: 0.6}),
    # Planning needs all kinds, including prior asset selections, to assess coverage.
    _profile(CONSUMER_PLANNER, {K.METRIC_DEF: 1.0, K.ASSET_META: 1.0, K.BUSINESS_TERM: 0.9, K.DIMENSION: 0.9, K.PAIR: 0.8}),
    # Select knowledge relevant to the role.
    _profile(recall_consumer("bi_asset_discovery"), {K.ASSET_META: 1.2, K.METRIC_DEF: 1.0, K.PAIR: 1.0}, topk=6),
    _profile(recall_consumer("lineage_discovery"), {K.ASSET_META: 1.2, K.METRIC_DEF: 1.0, K.PAIR: 0.8}, topk=6),   # Retain blocks with asset IDs for lineage seeds.
    _profile(recall_consumer("caliber_lookup"), {K.METRIC_DEF: 1.3, K.BUSINESS_TERM: 1.0, K.ASSET_META: 0.8, K.DIMENSION: 0.8}, topk=8),
    _profile(recall_consumer("dim_value_resolver"), {K.DIMENSION: 1.5, K.BUSINESS_TERM: 0.8, K.ASSET_META: 0.6}, topk=5),
    _profile(recall_consumer("omni_discovery"), {K.METRIC_DEF: 1.0, K.ASSET_META: 1.0, K.BUSINESS_TERM: 0.9, K.DIMENSION: 0.9, K.PAIR: 0.8}, topk=8),
    # Exclude history summaries from synonym expansion during verification and selection.
    _profile(CONSUMER_CHECKS, {K.METRIC_DEF: 1.0, K.BUSINESS_TERM: 1.0, K.DIMENSION: 1.0, K.ASSET_META: 1.0}),
    _profile(CONSUMER_SELECTION, {K.METRIC_DEF: 1.0, K.BUSINESS_TERM: 1.0, K.DIMENSION: 1.0, K.ASSET_META: 1.0}),
])


def build_view(profile: KnowledgeProfile, injected: list[KnowledgeItem]) -> KnowledgeView:
    """Select by weighted relevance within the consumer's limits and preserve global selection order."""
    excluded: list[DroppedKnowledge] = []
    eligible: list[tuple[int, KnowledgeItem, float]] = []
    for pos, it in enumerate(injected):
        w = profile.kinds.get(it.kind)
        if w is None:
            excluded.append(DroppedKnowledge(item_id=it.id, title=it.title, reason="kind_filtered", detail=f"kind={it.kind.value}"))
        else:
            eligible.append((pos, it, it.relevance * w))

    kept: dict[int, KnowledgeItem] = {}
    used = 0
    for pos, it, score in sorted(eligible, key=lambda e: (-e[2], e[0])):
        if profile.topk is not None and len(kept) >= profile.topk:
            excluded.append(DroppedKnowledge(item_id=it.id, title=it.title, reason="topk", detail=f"score={score:.3f} topk={profile.topk}"))
            continue
        cost = max(1, it.token_cost)
        if profile.token_budget is not None and used + cost > profile.token_budget:
            excluded.append(DroppedKnowledge(item_id=it.id, title=it.title, reason="over_budget", detail=f"cost={cost} > remaining={profile.token_budget - used}"))
            continue
        kept[pos] = it
        used += cost
    return KnowledgeView(consumer=profile.consumer, item_ids=[kept[p].id for p in sorted(kept)], token_budget=profile.token_budget,
                         used_tokens=used, excluded=excluded)


def build_views(injected: list[KnowledgeItem], profiles: Mapping[str, KnowledgeProfile] | list[KnowledgeProfile] | None = None) -> dict[str, KnowledgeView]:
    ps = DEFAULT_PROFILES.values() if profiles is None else (profiles.values() if isinstance(profiles, Mapping) else profiles)
    return {p.consumer: build_view(p, injected) for p in ps}
