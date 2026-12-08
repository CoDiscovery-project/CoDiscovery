"""Runtime configuration and environment defaults."""
from __future__ import annotations

from pathlib import Path
from typing import ClassVar, Literal

from pydantic import Field

from pydantic_settings import BaseSettings, SettingsConfigDict

_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    HOST: str = "0.0.0.0"
    PORT: int = 8080
    LOG_LEVEL: str = "info"
    # Use the bundled catalog and local services.
    DEMO_MODE: ClassVar[bool] = True
    DEMO_RATE_LIMIT_PER_MIN: float = 30.0   # Requests allowed per client per minute.
    DEMO_RATE_BURST: int = 15               # Maximum burst size.
    DEMO_TRUST_PROXY: bool = False           # Trust the rightmost forwarded address only behind a trusted reverse proxy.
    CORS_ORIGINS: str = "*"      # Comma-separated allowed origins.

    PREINJECT_TOKEN_BUDGET: int = 500      # Hard context budget in tokens.
    PREINJECT_TAU: float = 0.001            # Stop when the best marginal gain per token falls below this value.
    PREINJECT_PAIR_TOPK: int = 5            # Maximum number of matched historical queries.
    PREINJECT_PAIR_MIN_SIM: float = 0.3     # Minimum history similarity.
    PREINJECT_RETRIEVAL_TOPK: int = 10
    # Negative weights penalize conflict and redundancy; positive weights reward synergy.
    PREINJECT_W_REDUNDANCY: float = 1.0
    PREINJECT_W_CONFLICT: float = 1.5
    PREINJECT_W_SYNERGY: float = 0.2
    PREINJECT_INCONSISTENT_DISCOUNT: float = 0.7   # Discount utility for potentially inconsistent records.
    PREINJECT_VIEWS_ENABLED: bool = True    # Project selected knowledge into consumer-specific views.

    MAX_PARALLEL_AGENTS: int = 4            # Default concurrency when the request supplies no limit.
    PLANNER_NUM_CANDIDATES: int = 3         # Number of rule-generated candidates; model proposals have a separate limit.
    PLANNER_LLM_EXTRA: int = 0
    PLANNER_REQUIRE_BI_ASSET: bool = False  # Require a BI asset for entry classification when enabled.
    PLANNER_LLM_LEVEL_ENABLED: bool = False  # Use rule-based level assessment when the model is unavailable.
    # Score = coverage weight x coverage + parallelism weight x parallelism - cost weight x cost.
    PLANNER_W_COVERAGE: float = 0.6         # α
    PLANNER_W_PARALLEL: float = 0.2         # β
    PLANNER_W_COST: float = 0.2             # γ

    RECALL_TIMEOUT_SEC: float = 15.0
    RECALL_FIRST_ROUND_VARIANT: Literal["A", "B", "C", "legacy"] | None = None
    RECALL_SCHEMA_FILTER_QUERY: bool = False
    RECALL_REFINED_FIRST_ROUND: bool = False
    RECALL_SELECTION_LIMIT: int = Field(default=30, ge=1)

    SELECTION_DERIVED_MEASURE_ENABLED: bool = False
    SELECTION_SINGLE_SOURCE_COVERAGE: bool = False
    SELECTION_ATTRIBUTE_LOOKUP: bool = False
    SELECTION_ACCOUNT_KPI_REVIEW: bool = False
    SELECTION_HIVE_SCHEMA_ENABLED: bool = False


    RECALL_ROLE_TIMEOUT_SEC: float = 30.0
    # Role templates control query rewriting, result review and collaboration.
    # Rules take over after model failures or budget exhaustion.
    RECALL_LLM_ENABLED: bool = False
    RECALL_LLM_MAX_CALLS: int = 40          # Shared across all agents in one retrieval run.
    RECALL_LLM_CONCURRENCY: int = 8         # Maximum concurrent model calls.
    RECALL_LLM_TIMEOUT_SEC: float = 30.0    # Seconds per call.
    # Limits apply per metric and channel; supplemental retrievals have their own cap.
    RECALL_MIN_LIMIT: int = 3
    RECALL_MAX_LIMIT: int = 30
    RECALL_MAX_SUPPLEMENTS: int = 2
    COLLAB_DIRECT_THRESHOLD: float = 0.6    # Direct routing requires sufficient confidence and matching domain coverage.
    COLLAB_VOLUNTEER_MIN: float = 0.4       # Minimum fit for a volunteer response.
    COLLAB_ACCEPT_MIN: float = 0.3          # Minimum fit to accept a directed request.
    COLLAB_ADOPT_MIN_CONF: float = 0.3      # Minimum confidence for adopting a response.
    COLLAB_WAIT_SEC: float = 5.0            # Maximum wait for another agent's evidence card, in seconds.
    COLLAB_QUALITY_ALPHA: float = 0.2       # Step size for the quality estimate.
    # Discoveries may trigger another role to investigate a related asset or definition.
    COLLAB_HANDOFF_ENABLED: bool = True
    COLLAB_HANDOFF_MAX_DEPTH: int = 2       # Hop limit; an agent's own request starts at zero.
    COLLAB_HANDOFF_FANOUT: int = 2          # Maximum follow-ups per card.
    COLLAB_HANDOFF_MAX_TOTAL: int = 12      # Total handoff budget per run.

    EXEC_MAX_ATTEMPTS: int = 3

    UI_HTML_PATH: ClassVar[Path] = _ROOT.parent / "index.html"

    PROMPTS_DIR: ClassVar[Path] = _ROOT / "prompts"

    model_config = SettingsConfigDict(env_prefix="", case_sensitive=False, env_file=None, extra="ignore")

settings = Settings()
