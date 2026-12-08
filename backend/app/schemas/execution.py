"""Execution and feedback result types."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from .knowledge import VerifiedPair


class StepResult(BaseModel):
    step_id: str                     # resolve_fields | build_query | run_query | ...
    status: Literal["ok", "failed", "rolled_back", "skipped"] = "ok"
    output: Any = None
    error: str = ""
    verified: bool = False           # A retry can retain verified upstream steps.


class CheckResult(BaseModel):
    name: str                        # non_empty | schema_match | metric_range | grain_consistency ...
    passed: bool
    detail: str = ""
    step_id: str | None = None       # Step responsible for this verification check.


class VerificationReport(BaseModel):
    checks: list[CheckResult] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(c.passed for c in self.checks)


class FailureAttribution(BaseModel):
    suspect_step: str                # Earliest suspect step.
    reason: str
    rollback_to: str                 # Resume from this step.
    retained_steps: list[str] = Field(default_factory=list)  # Verified predecessors retained across rollback.
    next_action: Literal["retry_step", "switch_asset", "give_up"] = "retry_step"


class ExecutionAttempt(BaseModel):
    attempt: int
    asset_id: str
    steps: list[StepResult] = Field(default_factory=list)
    verification: VerificationReport = Field(default_factory=VerificationReport)
    attribution: FailureAttribution | None = None


class ExecutionResult(BaseModel):
    status: Literal["success", "failed"] = "failed"
    asset_id: str | None = None
    data_preview: Any = None
    attempts: list[ExecutionAttempt] = Field(default_factory=list)
    verified_pair: VerifiedPair | None = None   # First verified pair, for display.
    verified_pairs: list[VerifiedPair] = Field(default_factory=list)   # Only fully verified candidates can update history.
    feedback_written: bool = False
