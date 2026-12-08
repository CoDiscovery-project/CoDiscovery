"""Stage dependencies. Tests can inject each service independently."""
from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass, field

from .llm_client import LLMClient, NullLLM
from .services.demo_data import DEMO_ASSETS, DEMO_KNOWLEDGE
from .services.fakes import FakeBIRetrieval, FakeEngine, FakeKnowledgeRetrieval, FakeLineageRetrieval, FakePermission
from .services.protocols import (
    AssetCatalog, HiveSchemaReader, BIAssetRetrieval, CaliberRetrieval, DatasetMetadata, ExecutionEngine, KnowledgeHybridRetrieval, LineageRetrieval, PermissionService,
)
from .settings import Settings, settings as _default_settings
from .collab.registry import ProfileRegistry
from .stores import InMemoryPairStore, VerifiedPairStore, ReadOnlyJsonlPairStore


@dataclass
class Deps:
    pair_store: VerifiedPairStore = field(default_factory=InMemoryPairStore)
    kh: KnowledgeHybridRetrieval = field(default_factory=FakeKnowledgeRetrieval)
    bi: BIAssetRetrieval = field(default_factory=FakeBIRetrieval)               # BI asset retrieval.
    lineage: LineageRetrieval = field(default_factory=FakeLineageRetrieval)     # Table and field lineage.
    caliber_kb: CaliberRetrieval = field(default_factory=FakeKnowledgeRetrieval)  # Metric definitions.
    permission: PermissionService = field(default_factory=FakePermission)
    engine: ExecutionEngine = field(default_factory=FakeEngine)
    llm: LLMClient = field(default_factory=NullLLM)
    profiles: ProfileRegistry = field(default_factory=ProfileRegistry)          # Role capability registry.
    settings: Settings = field(default_factory=lambda: _default_settings)
    dataset_metadata: DatasetMetadata | None = None
    asset_catalog: AssetCatalog | None = None
    hive_schema: HiveSchemaReader | None = None
    account_kpi_schema: HiveSchemaReader | None = None


def build_default_deps(s: Settings | None = None) -> Deps:
    """Bind the pipeline exclusively to the packaged synthetic catalog and history."""
    s = s or _default_settings
    history = Path(__file__).resolve().parents[1] / "data" / "demo_history.jsonl"
    return Deps(
        settings=s,
        kh=FakeKnowledgeRetrieval(DEMO_KNOWLEDGE),
        bi=FakeBIRetrieval(DEMO_ASSETS),
        lineage=FakeLineageRetrieval(DEMO_ASSETS),
        caliber_kb=FakeKnowledgeRetrieval(DEMO_KNOWLEDGE),
        pair_store=ReadOnlyJsonlPairStore(history),
        profiles=ProfileRegistry(alpha=s.COLLAB_QUALITY_ALPHA),
    )
