"""Store verified query, knowledge and asset associations for future retrieval."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Protocol

from ..schemas.knowledge import VerifiedPair
from ..text_utils import dice


class VerifiedPairStore(Protocol):
    def add(self, pair: VerifiedPair) -> None: ...
    def get(self, pair_id: str) -> VerifiedPair | None: ...
    def search(self, terms: list[str], topk: int) -> list[tuple[VerifiedPair, float]]: ...
    def record_outcome(self, pair_ids: list[str], success: bool) -> None: ...
    def all(self) -> list[VerifiedPair]: ...


class InMemoryPairStore:
    def __init__(self) -> None:
        self._pairs: dict[str, VerifiedPair] = {}
        self._lock = threading.Lock()

    def add(self, pair: VerifiedPair) -> None:
        with self._lock:
            old = self._pairs.get(pair.pair_id)
            if old:  # Preserve counters when a pair is verified again.
                pair.hit_count, pair.success_count = old.hit_count, old.success_count
            self._pairs[pair.pair_id] = pair

    def get(self, pair_id: str) -> VerifiedPair | None:
        return self._pairs.get(pair_id)

    def search(self, terms: list[str], topk: int) -> list[tuple[VerifiedPair, float]]:
        # Rank historical queries by Dice similarity.
        q = set(terms)
        scored = [(p, dice(q, set(p.terms))) for p in self._pairs.values()]
        scored = [(p, s) for p, s in scored if s > 0]
        scored.sort(key=lambda x: (x[1], x[0].success_count), reverse=True)
        return scored[:topk]

    def record_outcome(self, pair_ids: list[str], success: bool) -> None:
        with self._lock:
            for pid in pair_ids:
                p = self._pairs.get(pid)
                if p:
                    p.hit_count += 1
                    p.success_count += int(success)

    def all(self) -> list[VerifiedPair]:
        return list(self._pairs.values())


class JsonlPairStore(InMemoryPairStore):
    """Persist verified pairs as JSON Lines."""

    def __init__(self, path: Path) -> None:
        super().__init__()
        self.path = Path(path)
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    p = VerifiedPair.model_validate_json(line)
                    self._pairs[p.pair_id] = p

    def _flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            "\n".join(json.dumps(p.model_dump(mode="json"), ensure_ascii=False) for p in self._pairs.values()) + "\n",
            encoding="utf-8",
        )
        tmp.replace(self.path)

    def add(self, pair: VerifiedPair) -> None:
        super().add(pair)
        self._flush()

    def record_outcome(self, pair_ids: list[str], success: bool) -> None:
        super().record_outcome(pair_ids, success)
        self._flush()


class ReadOnlyJsonlPairStore(JsonlPairStore):
    """Load a read-only seed file and keep subsequent changes in process memory."""

    def _flush(self) -> None:
        return None


def build_pair_store(backend: str, path: Path) -> VerifiedPairStore:
    if backend == "jsonl_ro":
        return ReadOnlyJsonlPairStore(path)
    return JsonlPairStore(path) if backend == "jsonl" else InMemoryPairStore()
