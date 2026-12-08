"""Score feasible workflows by coverage, parallelism and agent cost."""
from __future__ import annotations

import statistics
from typing import Any

from ...errors import ContractValidationError
from ...schemas.workflow import CandidateWorkflow, PlanContext, WorkflowGraph
from .coverage import covered_pairs, node_duration, pending_keys, schedule
from .feasibility import check_feasibility

ROUND = 9


def score_graph(graph: WorkflowGraph, pc: PlanContext) -> dict[str, Any]:
    sched = schedule(graph, pc)                       # Reject cycles before scoring.
    N = len(graph.nodes)
    W = sum(node_duration(n, pc) for n in graph.nodes)
    M = max((s.end for s in sched), default=0)
    hit = covered_pairs(graph, pc)
    total = len(pc.units)
    c0 = sum(1 for u in pc.units if u.covered)
    cov = (c0 + len(hit)) / total if total else 1.0
    par = 0.0 if W <= 0 else (1.0 if W == 1 else (W - M) / (W - 1))
    n_ref = max(1, len(pending_keys(pc)) + len(pc.required_dims))
    cost = N / n_ref
    terms = {"coverage_term": pc.w_coverage * cov, "parallel_term": pc.w_parallel * par, "cost_term": pc.w_cost * cost}
    return {
        "score": round(terms["coverage_term"] + terms["parallel_term"] - terms["cost_term"], ROUND),
        "coverage": round(cov, ROUND), "parallelism": round(par, ROUND), "cost": round(cost, ROUND),
        "agents": N, "work": W, "makespan": M, "n_ref": n_ref,
        "covered_total": c0 + len(hit), "units_total": total,
        **{k: round(v, ROUND) for k, v in terms.items()},
        "schedule": sched, "covered_pairs": sorted(hit),
    }


def degree_std(graph: WorkflowGraph) -> float:
    """Compute the population standard deviation of node degrees for use in tie-breaking."""
    if not graph.nodes:
        return 0.0
    deg = {n.id: 0 for n in graph.nodes}
    for e in graph.edges:
        for i in (e.src, e.dst):
            if i in deg:
                deg[i] += 1
    return statistics.pstdev(deg.values())


_BREAKDOWN = ("coverage", "parallelism", "cost", "agents", "work", "makespan", "n_ref", "covered_total", "units_total",
              "coverage_term", "parallel_term", "cost_term")


def evaluate(graph: WorkflowGraph, pc: PlanContext, *, name: str, source: str = "rule", rationale: str = "") -> CandidateWorkflow:
    violations = check_feasibility(graph, pc)
    try:
        s = score_graph(graph, pc)
    except ContractValidationError:
        return CandidateWorkflow(name=name, graph=graph, source=source, rationale=rationale, feasible=False, violations=violations,
                                 score_breakdown={"degree_std": 0.0})
    return CandidateWorkflow(
        name=name, graph=graph, source=source, rationale=rationale, score=s["score"], schedule=s["schedule"], covered_pairs=s["covered_pairs"],
        feasible=not violations, violations=violations,
        score_breakdown={k: float(s[k]) for k in _BREAKDOWN} | {"degree_std": round(degree_std(graph), ROUND)},
    )


def _key(c: CandidateWorkflow):
    return (-round(c.score, ROUND), round(degree_std(c.graph), ROUND), len(c.graph.nodes), c.name)


def pick_best(cands: list[CandidateWorkflow]) -> CandidateWorkflow | None:
    """Choose the best feasible graph; break ties by degree balance, node count and name."""
    feas = [c for c in cands if c.feasible]
    return min(feas, key=_key) if feas else None


def rank_candidates(cands: list[CandidateWorkflow]) -> list[CandidateWorkflow]:
    return sorted([c for c in cands if c.feasible], key=_key) + sorted([c for c in cands if not c.feasible], key=lambda c: (len(c.violations), c.name))
