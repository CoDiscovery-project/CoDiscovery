"""Stage-specific exceptions used in streamed error events."""
from __future__ import annotations


class StageError(Exception):
    """A pipeline stage failed."""

    def __init__(self, stage: str, message: str):
        super().__init__(f"[{stage}] {message}")
        self.stage = stage
        self.message = message


class ContractValidationError(StageError):
    """A task contract or workflow graph violates its constraints."""


class UpstreamError(StageError):
    """An external service call failed."""
