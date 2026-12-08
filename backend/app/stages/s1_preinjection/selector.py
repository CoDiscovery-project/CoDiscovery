"""Select knowledge by marginal utility per token, accounting for redundancy, conflict and synergy."""
from __future__ import annotations

from dataclasses import dataclass

from ...schemas.knowledge import DroppedKnowledge, KnowledgeItem, KnowledgeKind, SelectionStep
from ...text_utils import text_similarity


@dataclass(frozen=True)
class SelectorParams:
    tau: float = 0.001           # Minimum marginal gain per token.
    redundancy: float = 1.0      # Redundancy penalty scales with similarity and the smaller utility.
    conflict: float = 1.5        # Conflict penalty uses the smaller utility.
    synergy: float = 0.2         # Synergy reward uses the smaller utility.
    sim_floor: float = 0.3       # Minimum similarity for a redundancy penalty.
    dup_sim: float = 0.6         # Threshold separating duplicate definitions from conflicting definitions.


@dataclass
class SelectionOutcome:
    selected: list[KnowledgeItem]
    dropped: list[DroppedKnowledge]
    trace: list[SelectionStep]
    used_tokens: int


def utility(item: KnowledgeItem) -> float:
    return max(0.0, min(1.0, item.relevance))


def cost(item: KnowledgeItem) -> int:
    return max(1, item.token_cost)


def _topic(item: KnowledgeItem) -> str:
    return item.title.strip().casefold()


def interaction(a: KnowledgeItem, b: KnowledgeItem, p: SelectorParams) -> tuple[float, str]:
    """Return the interaction weight and its classification for two knowledge blocks."""
    m = min(utility(a), utility(b))
    sim = text_similarity(f"{a.title} {a.content}", f"{b.title} {b.content}")
    if a.kind == b.kind != KnowledgeKind.PAIR and _topic(a) == _topic(b) and sim < p.dup_sim:
        return -p.conflict * m, "conflict"           # Conflicting definitions of the same concept.
    if sim >= p.sim_floor:
        return -p.redundancy * sim * m, "redundant"  # Repeated evidence for the same concept.
    if a.kind != b.kind and set(a.asset_ids) & set(b.asset_ids):
        return p.synergy * m, "synergy"              # Complementary evidence about one asset.
    return 0.0, ""


def _interaction_matrix(items: list[KnowledgeItem], p: SelectorParams) -> dict[tuple[int, int], tuple[float, str]]:
    n = len(items)
    return {(i, j): interaction(items[i], items[j], p) for i in range(n) for j in range(i + 1, n)}


def _w(mat, i: int, j: int) -> tuple[float, str]:
    return mat[(i, j)] if i < j else mat[(j, i)]


def greedy_select(items: list[KnowledgeItem], capacity: int, p: SelectorParams) -> SelectionOutcome:
    mat = _interaction_matrix(items, p)
    u = [utility(it) for it in items]
    c = [cost(it) for it in items]
    remaining = set(range(len(items)))
    chosen: list[int] = []
    dropped: list[DroppedKnowledge] = []
    trace: list[SelectionStep] = []
    used = 0

    def delta(k: int) -> float:
        return u[k] + sum(_w(mat, j, k)[0] for j in chosen)

    while remaining:
        # A block that no longer fits cannot fit at a later iteration.
        for k in sorted(k for k in remaining if used + c[k] > capacity):
            remaining.discard(k)
            dropped.append(DroppedKnowledge(item_id=items[k].id, title=items[k].title, reason="over_budget",
                                            detail=f"cost={c[k]} > remaining={capacity - used}"))
        if not remaining:
            break
        best = max(remaining, key=lambda k: (delta(k) / c[k], u[k], -k))
        d = delta(best)
        if d / c[best] < p.tau:
            break
        trace.append(SelectionStep(
            step=len(trace) + 1, item_id=items[best].id, utility=round(u[best], 4), cost=c[best],
            delta=round(d, 4), ratio=round(d / c[best], 6),
            interactions={items[j].id: round(_w(mat, j, best)[0], 4) for j in chosen if _w(mat, j, best)[0]},
        ))
        chosen.append(best)
        used += c[best]
        remaining.discard(best)

    # Report the dominant penalty or insufficient gain per token.
    for k in sorted(remaining):
        pen: dict[str, float] = {}
        for j in chosen:
            w, label = _w(mat, j, k)
            if w < 0:
                pen[label] = pen.get(label, 0.0) - w
        label, amt = max(pen.items(), key=lambda x: x[1], default=("", 0.0))
        reason = label if amt >= 0.5 * u[k] and label else "low_gain"
        dropped.append(DroppedKnowledge(item_id=items[k].id, title=items[k].title, reason=reason,
                                        detail=f"Δ={delta(k):.4f} cost={c[k]} Δ/c={delta(k) / c[k]:.6f} < τ={p.tau}"))
    return SelectionOutcome([items[k] for k in chosen], dropped, trace, used)
