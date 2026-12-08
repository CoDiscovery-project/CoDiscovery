"""Selection results organized into primary assets, alternatives and discarded candidates."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


from .dataset_metadata import DatasetCheck


class Hit(BaseModel):
    """Record where a business term matched, preserving field aliases and key markers."""

    term: str
    type: Literal["metric", "dimension"]
    matched: str
    location: str                      # fields[i] / name / description / tags[i] / metric_ids[i] / supported_dims[i] / knowledge_context[i]
    how: Literal["exact", "synonym", "partial", "inferred"]


class Miss(BaseModel):
    term: str
    type: Literal["metric", "dimension"]
    note: str = ""


class Reason(BaseModel):
    conclusion: str = ""               # Short decision rationale.
    hits: list[Hit] = Field(default_factory=list)
    misses: list[Miss] = Field(default_factory=list)
    rules: list[str] = Field(default_factory=list)          # Selection rules used.
    downweights: list[str] = Field(default_factory=list)    # Ranking signals suppressed by another rule.
    blind_spots: list[str] = Field(default_factory=list)    # Only cite gaps reported by the backend.


class FieldRef(BaseModel):
    """A field the selected primary asset contributes to the query."""

    field_name: str
    field_alias: str = ""
    role: Literal["metric", "dimension"]
    dim_values: list[str] | None = None     # Named values or required slice filters.
    note: str = ""                          # Field-specific instructions for querying the selected asset.


class RankScore(BaseModel):
    asset_id: str
    dims: dict[str, float] = Field(default_factory=dict)    # Ranking dimensions used in the comparison.
    weights: dict[str, float] = Field(default_factory=dict)  # Weights used to compute the displayed composite score.
    total: float = 0.0                                      # The displayed score summarizes evidence; priority rules determine rank.


class AssetDecision(BaseModel):
    asset_id: str
    role: Literal["primary", "alternate", "discarded"]
    reason: Reason = Field(default_factory=Reason)
    covers: list[str] = Field(default_factory=list)         # Metrics for which this asset was selected or considered.
    query_fields: list[FieldRef] = Field(default_factory=list)   # Applies only to a primary asset.
    score: RankScore | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    needs_permission: bool = False                          # Access must be requested before use.
    rule_ids: list[str] = Field(default_factory=list)

    @property
    def rationale(self) -> str:
        return self.reason.conclusion


class GroupOutcome(BaseModel):
    """Selection outcome for one metric."""

    caliber: str
    primary: str | None = None
    mode: Literal["llm", "rule"] = "rule"
    fallback_reason: str = ""
    keywords: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class SelectionResult(BaseModel):
    dataset_checks: dict[str, DatasetCheck] = Field(default_factory=dict)
    primary: list[AssetDecision] = Field(default_factory=list)
    alternates: list[AssetDecision] = Field(default_factory=list)
    discarded: list[AssetDecision] = Field(default_factory=list)
    knowledge_refs: list[str] = Field(default_factory=list)      # Knowledge cited by the selection decision.
    ranking: list[RankScore] = Field(default_factory=list)       # Full ranking retained for replay.
    risk_flags: list[str] = Field(default_factory=list)          # Coverage, definition or partition risks.
    warnings: list[str] = Field(default_factory=list)            # Warnings from contract validation and selection review.
    groups: list[GroupOutcome] = Field(default_factory=list)
    mode: Literal["llm", "rule", "mixed"] = "rule"

    def decision(self, asset_id: str) -> AssetDecision | None:
        return next((d for d in (*self.primary, *self.alternates, *self.discarded) if d.asset_id == asset_id), None)
