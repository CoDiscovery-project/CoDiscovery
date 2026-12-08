"""Build structurally distinct candidate graphs from available roles, dependencies and metric assignments."""
from __future__ import annotations

from ...roles import RoleSpec
from ...schemas.workflow import CandidateWorkflow, EdgeKind, PlanContext, WorkflowEdge, WorkflowGraph, WorkflowNode
from .coverage import asap, concurrency_violations

DIMVAL = "dim_value_resolver"


def node_id(role: str, targets: list[str]) -> str:
    return f"{role}@{'+'.join(targets)}" if targets else role


def make_node(spec: RoleSpec, targets: list[str]) -> WorkflowNode:
    sub = spec.description.split(": ")[0] + (f"({', '.join(targets)})" if targets else "")
    return WorkflowNode(id=node_id(spec.name, targets), role=spec.name, subtask=sub, phase=spec.phase,  # type: ignore[arg-type]
                        channels=sorted(spec.channels), targets=list(targets))


def repair_width(graph: WorkflowGraph, pc: PlanContext) -> WorkflowGraph:
    """Serialize excess work behind the earliest finishing active node until the schedule satisfies its limits."""
    nodes = {n.id: n for n in graph.nodes}
    for _ in range(len(graph.nodes) ** 2 + 8):
        viol = concurrency_violations(asap(graph, pc), nodes, pc)
        if not viol:
            break
        _, kind, active = viol[0]
        limit = max(1, pc.max_parallel if kind == "peak" else pc.role_limits[kind])
        graph.edges.append(WorkflowEdge(src=active[limit - 1], dst=active[limit], kind=EdgeKind.THEN))
    return graph


def _signature(g: WorkflowGraph) -> tuple:
    return (tuple(sorted((n.id, tuple(n.targets)) for n in g.nodes)), tuple(sorted((e.src, e.dst, e.kind.value) for e in g.edges)))


class _Builder:
    def __init__(self, pc: PlanContext, specs: dict[str, RoleSpec], dim_resolve: bool):
        self.pc, self.specs, self.dim_resolve = pc, specs, dim_resolve
        pend: dict[str, list[str]] = {ch: [] for ch in pc.channels}          # Outstanding metrics by channel.
        for u in pc.pending_units():
            pend[u.channel].append(u.caliber)
        self.pend = pend
        self.calibers = [m for m in pc.metrics if any(m in v for v in pend.values())]
        recall = [s for s in specs.values() if s.phase == "recall"]
        self.role_of = {ch: s.name for ch in pc.channels for s in recall if set(s.channels) == {ch}}
        self.omni = next((s.name for s in recall if set(pc.channels) <= set(s.channels) and len(s.channels) > 1), None)
        self.active = [ch for ch in pc.channels if self.role_of.get(ch) and pend[ch]]

    def extra_roles(self, provided: set[str], used: set[str]) -> list[str]:
        """Cover outstanding assessment dimensions with the smallest available set of roles."""
        sel = sorted((s for s in self.specs.values() if s.name not in used and s.name != DIMVAL), key=lambda s: s.name)
        remaining = {d for d in self.pc.required_dims if d not in provided}
        chosen: list[str] = []
        while remaining:
            best = max((s for s in sel if s.name not in chosen), key=lambda s: (len(set(s.dims) & remaining), -len(s.dims)), default=None)
            if not best or not (set(best.dims) & remaining):
                break
            chosen.append(best.name)
            remaining -= set(best.dims)
        return chosen

    def recall_nodes(self, split: set[str] | str) -> list[tuple[str, list[str]]]:
        """Assign a role and metric group to each node according to the split strategy."""
        if split in ("omni_split", "omni_batch"):
            if not self.omni:
                return []
            return [(self.omni, [m]) for m in self.calibers] if split == "omni_split" else ([(self.omni, list(self.calibers))] if self.calibers else [])
        out: list[tuple[str, list[str]]] = []
        for ch in self.active:
            cals = self.pend[ch]
            out += [(self.role_of[ch], [c]) for c in cals] if ch in split else [(self.role_of[ch], list(cals))]
        return out

    def build(self, split: set[str] | str) -> WorkflowGraph | None:
        recall = self.recall_nodes(split)
        if self.calibers and not recall:
            return None                                   # The required role may be unavailable in the current context.
        if self.dim_resolve and not isinstance(split, str) and DIMVAL in self.specs:
            recall.append((DIMVAL, []))
        provided = {d for r, _ in recall for d in self.specs[r].dims}
        sel = self.extra_roles(provided, {r for r, _ in recall})
        nodes = [make_node(self.specs[r], t) for r, t in recall] + [make_node(self.specs[r], list(self.pc.metrics) if self.specs[r].phase == "recall" else []) for r in sel]
        if not nodes:
            return None
        ids = {n.id for n in nodes}
        edges: list[WorkflowEdge] = []

        def dep(a: str, b: str):
            if a in ids and b in ids and a != b and not any(e.src == a and e.dst == b for e in edges):
                edges.append(WorkflowEdge(src=a, dst=b, kind=EdgeKind.DEP))

        bi_role, ln_role = self.role_of.get("bi"), self.role_of.get("graph")
        for r, t in recall:                               # A lineage node depends on BI nodes that cover its metrics.
            if r == ln_role:
                for r2, t2 in recall:
                    if r2 == bi_role and set(t) & set(t2):
                        dep(node_id(r2, t2), node_id(r, t))
        return WorkflowGraph(nodes=nodes, edges=edges)


def graph_style(g: WorkflowGraph) -> str:
    """Classify graph structure as parallel, multichannel per metric, or batched."""
    recall = [n for n in g.nodes if n.phase == "recall" and n.role != DIMVAL]
    if any(len(n.targets) > 1 for n in recall):
        return "batched"
    return "omni" if any(len(n.channels) > 1 for n in recall) else "parallel"


def _combo_name(split: set[str], channels: list[str]) -> str:
    if len(split) == len(channels):
        return "lanes"
    if not split:
        return "per_channel"
    return "split_" + "_".join(ch for ch in channels if ch in split)


_RATIONALE = {
    "lanes": "One pipeline per metric. Lineage follows BI retrieval while definition lookup runs in parallel.",
    "per_channel": "One agent per channel handles all metrics. Lineage waits for the full batch of BI results.",
    "per_caliber": "One agent per metric searches BI, lineage and definitions sequentially. Metrics run in parallel.",
    "single_agent": "One agent searches all channels and metrics sequentially.",
}


def generate_candidates(pc: PlanContext, specs: dict[str, RoleSpec], k: int | None = None, *, dim_resolve: bool = False) -> list[CandidateWorkflow]:
    """Generate unique workflow candidates; an optional limit applies before scoring."""
    b = _Builder(pc, specs, dim_resolve)
    plans: list[tuple[str, set[str] | str]] = []
    multi = len(b.calibers) > 1
    chans = b.active
    if chans:
        for mask in range(2 ** len(chans) - 1, -1, -1):          # Generate split strategies before fully batched strategies.
            split = {ch for i, ch in enumerate(chans) if mask >> i & 1}
            if not multi and split:                              # With one metric the split and batched strategies coincide.
                if len(split) != len(chans):
                    continue
            plans.append((_combo_name(split, chans), split))
    plans += [("per_caliber", "omni_split"), ("single_agent", "omni_batch")]
    out: list[CandidateWorkflow] = []
    seen: set[tuple] = set()
    for name, split in plans:
        g = b.build(split)
        if g is None:
            continue
        repair_width(g, pc)
        sig = _signature(g)
        if sig in seen:
            continue
        seen.add(sig)
        out.append(CandidateWorkflow(name=name, graph=g, rationale=_RATIONALE.get(name, f"Parallelize the {name.removeprefix('split_')} channel across metrics and batch the remaining channels.")))
        if k is not None and len(out) >= k:
            break
    return out


def pick_top(ranked: list[CandidateWorkflow], k: int) -> list[CandidateWorkflow]:
    """Retain the best graph and representatives of distinct execution strategies."""
    if k >= len(ranked):
        return list(ranked)
    feasible = [c for c in ranked if c.feasible]
    pool = feasible if len(feasible) >= k else ranked
    top: list[CandidateWorkflow] = [pool[0]] if pool else []
    seen = {graph_style(pool[0].graph)} if pool else set()
    for c in pool[1:]:
        st = graph_style(c.graph)
        if st not in seen and len(top) < k:
            top.append(c)
            seen.add(st)
    for c in pool:
        if len(top) >= k:
            break
        if c not in top:
            top.append(c)
    return sorted(top, key=lambda c: pool.index(c))
