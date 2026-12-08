"""Execute selected assets, verify results and retry from the first affected step."""
from __future__ import annotations

from ...schemas.execution import ExecutionResult
from ..base import RunContext, Stage
from .executor import execute_with_rollback


class ExecutionStage(Stage[ExecutionResult]):
    name = "stage6_execution"

    async def run(self, ctx: RunContext) -> ExecutionResult:
        return await execute_with_rollback(ctx)
