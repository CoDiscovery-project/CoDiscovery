"""Task contract produced during coordination."""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

from .intent import Intent


class ValueSource(str, Enum):
    """Provenance of a condition in the task contract."""

    USER = "user"                # Explicit user input or clarification.
    KNOWLEDGE = "knowledge"      # Retrieved knowledge such as a metric definition.
    DEFAULT_RULE = "default"     # Value supplied by a default rule.
    INFERRED = "inferred"        # Inferred or fallback value.


class Slot(BaseModel):
    value: Any = None
    source: ValueSource = ValueSource.DEFAULT_RULE
    rule_id: str | None = None   # Rule or knowledge ID establishing the value.
    note: str = ""


SLOT_NAMES = ("metrics", "caliber", "grain", "time_range", "dimensions", "filters")


class TaskContract(BaseModel):
    query: str
    intent: Intent | None = None                      # Classification produced during coordination.
    metrics: Slot = Field(default_factory=Slot)
    caliber: Slot = Field(default_factory=Slot)
    grain: Slot = Field(default_factory=Slot)
    time_range: Slot = Field(default_factory=Slot)
    dimensions: Slot = Field(default_factory=Slot)
    filters: Slot = Field(default_factory=Slot)
    extras: dict[str, Slot] = Field(default_factory=dict)
    status: Literal["ready"] = "ready"                # Preserve the response field for API compatibility.

    def slots(self) -> dict[str, Slot]:
        return {n: getattr(self, n) for n in SLOT_NAMES} | self.extras

    def provenance(self) -> dict[str, str]:
        """Return slot provenance for display and audit."""
        return {k: v.source.value for k, v in self.slots().items() if v.value not in (None, [], "")}
