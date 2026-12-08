"""Intent contract and provenance of the classification decision."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

IntentType = Literal["definition", "data_fetch", "discovery", "analysis", "other"]
IntentSubType = Literal["attribution", "trend", "prediction", "compare"]


class AssetRef(BaseModel):
    """Asset explicitly referenced in a user question."""

    kind: str
    id: str


class Intent(BaseModel):
    session_id: str = ""
    query: str
    query_normalized: str | None = None          # Resolved query when references require disambiguation.
    intent_type: IntentType = "other"
    intent_sub_type: IntentSubType | None = None  # Applies only to analysis intents.
    asset_refs: list[AssetRef] = Field(default_factory=list)
    domain: str | None = None                    # transaction | community | commercialization | resource_cost | overseas
    sub_domain: list[str] = Field(default_factory=list)   # Subdomains must belong to the domain's vocabulary.
    kb_intents: list[str] = Field(default_factory=list)   # Commercial retrieval intents apply only to commercialization.
    keywords: list[str] = Field(default_factory=list)     # Terms used for downstream retrieval.
    dim_terms: list[str] = Field(default_factory=list)    # Named dimension values included in the keyword set.
    time_hint: str | None = None                 # Verbatim time expression from the question.
    notes: str | None = None                     # Rules and unresolved ambiguities.

    source: Literal["llm", "rule"] = "rule"      # Identify model or rule-based classification.
    rule_ids: list[str] = Field(default_factory=list)     # Rules responsible for inference or fallback.
    fallback_reason: str = ""                    # Reason for using rule-based classification.
    warnings: list[str] = Field(default_factory=list)     # Expose validation warnings to downstream stages.
