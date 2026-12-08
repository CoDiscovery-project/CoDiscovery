"""Service interfaces for catalog retrieval, permissions and execution."""
from __future__ import annotations

from typing import Any, Protocol

from ..schemas.hive_schema import HiveSchema
from ..schemas.dataset_metadata import DatasetCatalog
from ..schemas.execution import StepResult
from ..schemas.knowledge import KnowledgeItem, RetrievalPack
from ..schemas.recall import CandidateAsset
from ..schemas.task import TaskContract


class AssetCatalog(Protocol):
    async def parent_permissions(self, ids: list[int], *, cookie: str | None) -> dict[int, bool]: ...
    async def search(self, query: str, *, keywords: list[str], cookie: str | None) -> list[CandidateAsset]: ...


class HiveSchemaReader(Protocol):
    async def fetch(self, asset_id: str, query: str, cookie: str | None) -> HiveSchema | None: ...


class DatasetMetadata(Protocol):
    async def fetch(self, ids: list[int], query: str, cookie: str | None) -> dict[int, DatasetCatalog]: ...


class BIAssetRetrieval(Protocol):
    """Retrieve certified BI assets using the intent-derived search parameters."""

    async def search(
        self, query: str, *, limit: int = 10, cookie: str | None = None, params: dict[str, Any] | None = None
    ) -> list[CandidateAsset]: ...

    async def get(self, asset_ids: list[str]) -> list[CandidateAsset]:
        """Resolve known asset IDs when retrieval can be skipped."""
        ...


class LineageRetrieval(Protocol):
    """Find related tables and fields through the lineage channel."""

    async def search(
        self, query: str, *, limit: int = 10, cookie: str | None = None, params: dict[str, Any] | None = None
    ) -> list[CandidateAsset]: ...


class CaliberRetrieval(Protocol):
    """Retrieve metric definitions, business terms and usage constraints."""

    async def search(
        self, query: str, *, limit: int = 10, cookie: str | None = None, params: dict[str, Any] | None = None
    ) -> list[KnowledgeItem]: ...


class KnowledgeHybridRetrieval(Protocol):
    """Retrieve a knowledge pack or search for individual knowledge items."""

    async def retrieve(
        self, query: str, *, user_id: str | None = None, cookie: str | None = None, max_tokens: int | None = None
    ) -> RetrievalPack: ...

    async def search(self, query: str, *, limit: int = 10) -> list[KnowledgeItem]: ...


class PermissionService(Protocol):
    async def check(self, user_id: str | None, asset: CandidateAsset) -> tuple[bool, str]: ...


class ExecutionEngine(Protocol):
    """Execute discrete steps that can be verified and retried independently."""

    def steps(self) -> list[str]: ...

    async def run_step(
        self, step_id: str, *, asset: CandidateAsset, contract: TaskContract, state: dict[str, Any]
    ) -> StepResult: ...
