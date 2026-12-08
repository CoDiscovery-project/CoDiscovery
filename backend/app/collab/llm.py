"""Bound model calls by run budget, concurrency and timeout, recording fallback statistics."""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from ..errors import UpstreamError
from ..llm_client import LLMClient, NullLLM
from ..schemas.collab import LLMUsage
from ..settings import Settings

logger = logging.getLogger(__name__)


class RecallLLM:
    def __init__(self, llm: LLMClient, settings: Settings) -> None:
        self._llm = llm
        self.enabled = bool(settings.RECALL_LLM_ENABLED) and not isinstance(llm, NullLLM)
        self.max_calls = max(0, int(settings.RECALL_LLM_MAX_CALLS))
        self._timeout = float(settings.RECALL_LLM_TIMEOUT_SEC)
        self._sem = asyncio.Semaphore(max(1, int(settings.RECALL_LLM_CONCURRENCY)))
        self._calls = self._failures = self._fallbacks = 0
        self._exhausted = False
        self._by_purpose: dict[str, int] = {}

    @property
    def has_budget(self) -> bool:
        """Check whether the current run has capacity for another model call."""
        return self.enabled and self._calls < self.max_calls

    async def json(self, purpose: str, prompt: str) -> dict[str, Any] | None:
        """Return a parsed response or None when the request fails or exceeds budget."""
        if not self.enabled:
            return None
        if self._calls >= self.max_calls:                     # The budget check and increment run without yielding.
            self._exhausted = True
            self._fallbacks += 1
            return None
        self._calls += 1
        self._by_purpose[purpose] = self._by_purpose.get(purpose, 0) + 1
        from ..stages.s2_coordination.agent import parse_llm_json   # Import locally to avoid a stage/collaboration cycle.
        async with self._sem:
            try:
                raw = await asyncio.wait_for(self._llm.complete(prompt=prompt, json_mode=True), timeout=self._timeout)
                return parse_llm_json(raw)
            except (UpstreamError, ValueError, asyncio.TimeoutError) as e:
                logger.info("recall LLM %s skipped: %s", purpose, e or type(e).__name__)
                self._failures += 1
                self._fallbacks += 1
                return None

    def usage(self) -> LLMUsage:
        return LLMUsage(enabled=self.enabled, calls=self._calls, failures=self._failures, fallbacks=self._fallbacks,
                        max_calls=self.max_calls, budget_exhausted=self._exhausted, by_purpose=dict(self._by_purpose))
