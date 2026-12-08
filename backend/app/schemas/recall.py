"""Candidate assets, evidence, blackboard observations and unresolved conflicts."""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

from .dataset_metadata import DatasetCheck
from .collab import Ask, AskMode, AskReply, CollabTrace, EvidenceCard, RelatedEntity, ReplyKind  # noqa: F401 - Re-export collaboration contracts.


class EvidenceKind(str, Enum):
    CALIBER = "caliber"
    GRAIN = "grain"
    FIELD = "field"
    PARTITION = "partition"
    FRESHNESS = "freshness"
    USAGE = "usage"
    OTHER = "other"


class Evidence(BaseModel):
    id: str
    asset_id: str
    kind: EvidenceKind
    statement: str                       # For example, DAU counts distinct user IDs.
    value: Any = None                    # Structured value used for conflict detection.
    role: str                            # Authoring role.
    source: str = ""                     # bi_asset | knowledge_hybrid | pair ...
    confidence: float = 0.5
    subject: str = ""                    # Metric assessed by this observation, if constrained.


class AssetMeta(BaseModel):
    grain: str | None = None
    partition_field: str | None = None
    partition_latest: str | None = None  # Latest known partition.
    fields: list[str] = Field(default_factory=list)
    owner: str | None = None
    permission_scope: str | None = None  # Access scope required for this asset.
    extra: dict[str, Any] = Field(default_factory=dict)
    description: str | None = None
    tags: list[str] = Field(default_factory=list)
    field_aliases: dict[str, str] = Field(default_factory=dict)   # Physical field name to display alias.
    field_roles: dict[str, str] = Field(default_factory=dict)     # Role of the physical field in the catalog.
    primary_keys: list[str] = Field(default_factory=list)         # Primary keys define the source grain.
    main_table: str | None = None                                 # Underlying table for this dataset.
    heat_30d: int | None = None
    ref_count: int | None = None
    is_summary_dashboard: bool = False                                      # Designates a high-level overview dashboard.
    is_strict: bool | None = None                                 # The chart carries its metric and retrieval rules.
    metric_ids: list[str] = Field(default_factory=list)           # Metrics displayed by a chart.
    supported_dims: list[str] = Field(default_factory=list)       # An empty list means that the chart permits all dimensions.
    cube_filters: dict[str, str] = Field(default_factory=dict)    # Required facet filters for a cube.
    sql_rules: list[str] = Field(default_factory=list)            # SQL restrictions such as a mandatory partition filter.
    knowledge_docs: list[str] = Field(default_factory=list)       # Related business glossary entries.
    domains: list[str] = Field(default_factory=list)              # Business domain of the asset.


class CandidateAsset(BaseModel):
    asset_id: str
    name: str
    asset_type: Literal["table", "dataset", "dashboard", "metric", "chart"] = "table"
    meta: AssetMeta = Field(default_factory=AssetMeta)
    evidence_ids: list[str] = Field(default_factory=list)
    found_by: list[str] = Field(default_factory=list)  # Preserve all discovering roles after deduplication.
    channels: list[str] = Field(default_factory=list)  # Source channels contributing to the candidate.
    retrieval_score: float = 0.0


class Conflict(BaseModel):
    """Preserve conflicting observations for explicit review."""

    asset_id: str
    topic: EvidenceKind
    evidence_ids: list[str]
    values: list[Any]
    note: str = ""


class BoardEntryKind(str, Enum):
    FINDING = "finding"
    CLAIM = "claim"          # Claim the need to avoid duplicate retrieval.
    BROADCAST = "broadcast"
    DECLINE = "decline"


class BoardEntry(BaseModel):
    seq: int
    author: str
    kind: BoardEntryKind
    topic: str
    payload: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 0.5


class RoleReport(BaseModel):
    node_id: str
    role: str
    status: Literal["ok", "failed", "timeout", "skipped"] = "ok"
    error: str = ""
    candidates: list[CandidateAsset] = Field(default_factory=list)
    evidences: list[Evidence] = Field(default_factory=list)
    asks: list[Ask] = Field(default_factory=list)
    replies: list[AskReply] = Field(default_factory=list)
    elapsed_ms: int = 0


class RecallSupplement(BaseModel):
    status: Literal["skipped", "queried", "unavailable"] = "skipped"
    gaps: list[str] = Field(default_factory=list)
    added_ids: list[str] = Field(default_factory=list)
    denied_ids: list[str] = Field(default_factory=list)
    unverified_parent_ids: list[str] = Field(default_factory=list)


class FirstRoundRecall(BaseModel):
    variant: Literal["A", "B", "C"]
    selection_limit: int
    selection_ids: list[str]
    catalog_owner: str | None = None
    catalog_status: Literal["skipped", "ok", "unavailable"] = "skipped"
    catalog_ids: list[str] = Field(default_factory=list)


class RecallResult(BaseModel):
    first_round: FirstRoundRecall | None = None
    dataset_checks: dict[str, DatasetCheck] = Field(default_factory=dict)
    supplement: RecallSupplement = Field(default_factory=RecallSupplement)
    candidates: list[CandidateAsset] = Field(default_factory=list)   # Deduplicated results.
    evidences: list[Evidence] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    role_reports: list[RoleReport] = Field(default_factory=list)
    board: list[BoardEntry] = Field(default_factory=list)
    raw_candidate_count: int = 0
    dedup_removed: int = 0
    cards: list[EvidenceCard] = Field(default_factory=list)              # Reusable investigation results.
    related_entities: list[RelatedEntity] = Field(default_factory=list)  # Related entities identified through knowledge retrieval.
    by_channel: dict[str, int] = Field(default_factory=dict)             # Asset counts grouped by source-channel combination.
    collab: CollabTrace = Field(default_factory=CollabTrace)             # Reuse, requests, declines and profile updates.
