"""Compute coverage over metric-channel pairs and schedule nodes at their earliest feasible start."""
from __future__ import annotations

from ...schemas.workflow import NodeSchedule, PlanContext, WorkflowGraph, WorkflowNode


def unit_key(caliber: str, channel: str) -> str:
    return f"{caliber}×{channel}"


def pending_keys(pc: PlanContext) -> list[str]:
    return [u.key for u in pc.pending_units()]


def _grid_channels(node: WorkflowNode, pc: PlanContext) -> list[str]:
    if pc.role_phase.get(node.role) != "recall":
        return []
    return [c for c in pc.role_channels.get(node.role, []) if c in pc.channels]


def node_pairs(node: WorkflowNode, pc: PlanContext) -> set[str]:
    """Return the residual coverage units served by this node."""
    pending = set(pending_keys(pc))
    return {k for m in (node.targets or pc.metrics) for ch in _grid_channels(node, pc) if (k := unit_key(m, ch)) in pending}


def node_duration(node: WorkflowNode, pc: PlanContext) -> int:
    ch = _grid_channels(node, pc)
    if not ch or not pending_keys(pc):                # A verification-only node has unit workload.
        return 1
    return max(1, len(node.targets or pc.metrics) * len(ch))


def asap(graph: WorkflowGraph, pc: PlanContext) -> dict[str, tuple[int, int]]:
    """Map each node to its start and finish times. Cycles invalidate the contract."""
    nodes = {n.id: n for n in graph.nodes}
    span: dict[str, tuple[int, int]] = {}
    for layer in graph.layers():
        for nid in layer:
            s = max((span[p][1] for p in graph.predecessors(nid)), default=0)
            span[nid] = (s, s + node_duration(nodes[nid], pc))
    return span


def schedule(graph: WorkflowGraph, pc: PlanContext) -> list[NodeSchedule]:
    span = asap(graph, pc)
    nodes = {n.id: n for n in graph.nodes}
    seen: set[str] = set()
    out: list[NodeSchedule] = []
    for nid in sorted(span, key=lambda i: (span[i][0], i)):
        new = node_pairs(nodes[nid], pc) - seen
        seen |= new
        s, e = span[nid]
        out.append(NodeSchedule(id=nid, start=s, end=e, duration=e - s, covers=sorted(new)))
    return out


def covered_pairs(graph: WorkflowGraph, pc: PlanContext) -> set[str]:
    hit: set[str] = set()
    for n in graph.nodes:
        hit |= node_pairs(n, pc)
    return hit


def concurrency_violations(span: dict[str, tuple[int, int]], nodes: dict[str, WorkflowNode], pc: PlanContext) -> list[tuple[int, str, list[str]]]:
    """Report concurrency violations per time slice, with nodes ordered by finish time and ID."""
    out: list[tuple[int, str, list[str]]] = []
    horizon = max((e for _, e in span.values()), default=0)
    for t in range(horizon):
        active = sorted((i for i, (s, e) in span.items() if s <= t < e), key=lambda i: (span[i][1], i))
        if len(active) > pc.max_parallel:
            out.append((t, "peak", active))
        by_role: dict[str, list[str]] = {}
        for i in active:
            by_role.setdefault(nodes[i].role, []).append(i)
        for role, ids in by_role.items():
            lim = pc.role_limits.get(role)
            if lim is not None and len(ids) > lim:
                out.append((t, role, ids))
    return out
