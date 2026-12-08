"""Check coverage, dependencies and role and global concurrency limits before scoring."""
from __future__ import annotations

from ...errors import ContractValidationError
from ...schemas.workflow import PlanContext, WorkflowGraph
from .coverage import asap, concurrency_violations


def check_feasibility(graph: WorkflowGraph, pc: PlanContext) -> list[str]:
    out: list[str] = []
    for r in sorted({n.role for n in graph.nodes if n.role not in pc.role_phase}):
        out.append(f"Role {r} is not registered")
    try:
        span = asap(graph, pc)
    except ContractValidationError as e:
        return out + [f"Invalid workflow graph: {e.message} (cycle or dangling edge)"]
    nodes = {n.id: n for n in graph.nodes}
    peak = max((len(ids) for _, kind, ids in concurrency_violations(span, nodes, pc) if kind == "peak"), default=0)
    if peak:
        out.append(f"Peak concurrency {peak} exceeds A_max={pc.max_parallel}")
    for _, kind, ids in concurrency_violations(span, nodes, pc):
        if kind != "peak":
            out.append(f"Role {kind} runs {len(ids)} nodes at once, above its concurrency limit {pc.role_limits[kind]}")
    provided = {d for n in graph.nodes for d in pc.role_dims.get(n.role, [])}
    for d in pc.required_dims:
        if d not in provided:
            out.append(f"No node provides the evaluation dimension {d}")
    return list(dict.fromkeys(out))
