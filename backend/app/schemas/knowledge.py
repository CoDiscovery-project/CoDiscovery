"""Types for knowledge retrieval, selection and distribution."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class KnowledgeKind(str, Enum):
    METRIC_DEF = "metric_def"          # Metric definitions.
    BUSINESS_TERM = "business_term"    # Business glossary.
    ASSET_META = "asset_meta"          # Asset metadata.
    DIMENSION = "dimension"
    PAIR = "pair"                      # Summary of a verified historical selection.


class KnowledgeOrigin(str, Enum):
    PAIR = "pair"            # History retrieval route.
    RETRIEVAL = "retrieval"  # Catalog retrieval route.


class KnowledgeItem(BaseModel):
    """Knowledge block with relevance-based utility and token cost."""

    id: str
    kind: KnowledgeKind
    title: str
    content: str
    origin: KnowledgeOrigin
    routes: list[str] = Field(default_factory=list)      # A block can be found by either or both routes.
    asset_ids: list[str] = Field(default_factory=list)   # Associated assets.
    terms: list[str] = Field(default_factory=list)       # Terms explicitly covered.
    relevance: float = 0.0                               # Relevance to the query in the unit interval.
    token_cost: int = 0
    source_pair_id: str | None = None
    source_uri: str = ""
    consistency: str = "none"                            # Consistency status reported by retrieval.


class KnowledgeSnapshot(BaseModel):
    """Snapshot the knowledge used by a verified historical query."""

    id: str
    kind: KnowledgeKind
    title: str
    content: str
    source_uri: str = ""


class RetrievalPack(BaseModel):
    """A catalog knowledge response, including partial retrieval information."""

    items: list[KnowledgeItem] = Field(default_factory=list)
    context_pack_id: str | None = None
    partial: bool = False
    failed_sources: list[str] = Field(default_factory=list)
    failed_reasons: list[dict[str, Any]] = Field(default_factory=list)


class DroppedKnowledge(BaseModel):
    item_id: str
    title: str = ""
    reason: str  # Reason for excluding a block from a selection or view.
    detail: str = ""


class SelectionStep(BaseModel):
    """One greedy selection decision, recorded for inspection and replay."""

    step: int
    item_id: str
    utility: float                                       # u_k
    cost: int                                            # c_k
    delta: float                                         # Δ(k|S)
    ratio: float                                         # Δ / c_k
    interactions: dict[str, float] = Field(default_factory=dict)   # Nonzero interactions with selected blocks.


class PairMatch(BaseModel):
    """A matched historical query."""

    pair_id: str
    query: str
    similarity: float
    asset_ids: list[str] = Field(default_factory=list)
    knowledge_titles: list[str] = Field(default_factory=list)
    token_cost: int = 0
    reliability: float = 1.0


class RouteStat(BaseModel):
    """Summary of one retrieval route before selection."""

    count: int = 0
    tokens: int = 0
    top_relevance: float = 0.0
    kinds: dict[str, int] = Field(default_factory=dict)


CONSUMER_COORDINATION = "coordination"
CONSUMER_PLANNER = "planner"
CONSUMER_SELECTION = "selection"
CONSUMER_CHECKS = "recall.checks"


def recall_consumer(role: str) -> str:
    """Name the knowledge view shared by instances of a given role."""
    return f"recall.{role}"


class KnowledgeView(BaseModel):
    """A consumer's subset of selected knowledge, represented by IDs."""

    consumer: str
    item_ids: list[str] = Field(default_factory=list)       # Preserve the order of selected knowledge.
    token_budget: int | None = None                         # An unspecified view budget imposes no additional limit.
    used_tokens: int = 0
    excluded: list[DroppedKnowledge] = Field(default_factory=list)   # reason: kind_filtered | topk | over_budget


class PreInjectionResult(BaseModel):
    injected: list[KnowledgeItem] = Field(default_factory=list)
    views: dict[str, KnowledgeView] = Field(default_factory=dict)    # A missing view falls back to the entire selection.
    dropped: list[DroppedKnowledge] = Field(default_factory=list)
    trace: list[SelectionStep] = Field(default_factory=list)
    token_budget: int = 0                                # Hard token budget.
    tau: float = 0.0                                     # Minimum gain per token.
    used_tokens: int = 0
    candidate_count: int = 0                             # Number of distinct candidate blocks.
    route_status: dict[str, str] = Field(default_factory=dict)   # pair/retrieval -> ok | partial:.. | failed:..
    route_stats: dict[str, RouteStat] = Field(default_factory=dict)
    pair_matches: list[PairMatch] = Field(default_factory=list)
    total_value: float = 0.0                             # Total utility is the sum of marginal gains.
    covered_terms: list[str] = Field(default_factory=list)
    uncovered_terms: list[str] = Field(default_factory=list)   # Used to determine whether further retrieval is warranted.
    pair_hits: int = 0
    retrieval_hits: int = 0

    @property
    def coverage(self) -> float:
        total = len(self.covered_terms) + len(self.uncovered_terms)
        return len(self.covered_terms) / total if total else 0.0

    def view(self, consumer: str) -> list[KnowledgeItem]:
        """Return the consumer's view, preserving an explicitly empty selection."""
        v = self.views.get(consumer)
        if v is None:
            return list(self.injected)
        wanted = set(v.item_ids)
        return [i for i in self.injected if i.id in wanted]

    def consumed_ids(self) -> set[str]:
        """Return all knowledge IDs seen by at least one consumer."""
        if not self.views:
            return {i.id for i in self.injected}
        return {i for v in self.views.values() for i in v.item_ids}


class VerifiedPair(BaseModel):
    """A verified historical query with its supporting knowledge and selected assets."""

    pair_id: str
    query: str
    terms: list[str] = Field(default_factory=list)
    asset_ids: list[str] = Field(default_factory=list)       # Primary assets precede alternatives.
    knowledge: list[KnowledgeSnapshot] = Field(default_factory=list)   # Knowledge snapshot used by the run.
    knowledge_ids: list[str] = Field(default_factory=list)
    contract_digest: dict[str, str] = Field(default_factory=dict)  # Contract conditions used to interpret the result.
    verification_checks: list[str] = Field(default_factory=list)
    verified_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    hit_count: int = 0           # Number of times selected as historical context.
    success_count: int = 0       # Number of uses followed by successful verification.
