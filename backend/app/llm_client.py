"""Offline model interface for the rule-based walkthrough."""
from typing import Protocol

from .errors import UpstreamError


class LLMUnavailable(UpstreamError):
    def __init__(self, message: str = "LLM not configured"):
        super().__init__("llm", message)


class LLMClient(Protocol):
    async def complete(self, *, prompt: str, system: str | None = None, json_mode: bool = False) -> str: ...


class NullLLM:
    async def complete(self, *, prompt: str, system: str | None = None, json_mode: bool = False) -> str:
        raise LLMUnavailable()
