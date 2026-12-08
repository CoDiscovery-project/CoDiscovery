"""Stage interface and run context. The pipeline stores each stage's result in the context."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from ..deps import Deps
from ..schemas.execution import ExecutionResult
from ..schemas.knowledge import PreInjectionResult
from ..schemas.recall import RecallResult
from ..schemas.selection import SelectionResult
from ..schemas.task import TaskContract
from ..schemas.workflow import PlanningResult

T = TypeVar("T")


@dataclass
class RunContext:
    query: str
    deps: Deps
    user_id: str | None = None
    cookie: str | None = None
    session_id: str = "default"
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    clarifications: dict[str, Any] = field(default_factory=dict)   # Optional user-supplied slot values.
    max_parallel: int | None = None        # Use the configured concurrency if the request omits it.
    confirmed_assets: dict[str, list[str]] = field(default_factory=dict)   # Confirmed assets by metric.

    # The pipeline fills these in as stages complete.
    preinjection: PreInjectionResult | None = None
    contract: TaskContract | None = None
    plan: PlanningResult | None = None
    recall: RecallResult | None = None
    selection: SelectionResult | None = None
    execution: ExecutionResult | None = None
    token_budget: int | None = None


class Stage(Generic[T]):
    """Stage names identify log entries and streamed events."""

    name: str = ""

    async def run(self, ctx: RunContext) -> T:  # pragma: no cover - interface
        raise NotImplementedError
