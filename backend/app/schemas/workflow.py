"""Workflow planning types."""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

from ..errors import ContractValidationError


class EdgeKind(str, Enum):
    THEN = "then"  # Sequence edge: destination starts after source.
    DEP = "dep"    # Dependency edge: destination consumes source output.


class EntryLevel(str, Enum):
    """The task-level entry classification derived from its subgoal coverage."""

    L0 = "L0"   # All goals are covered; proceed to execution.
    L1 = "L1"   # Verify uncertain definitions using known sources.
    L2 = "L2"   # Retrieve and select assets for uncovered goals.


class GoalStatus(str, Enum):
    """Coverage of an individual metric or dimension by the selected knowledge."""

    COVERED = "covered"        # Confirmed sources or identified assets with consistent definitions.
    DOUBTFUL = "doubtful"      # Known source with conflicting or missing definition evidence.
    UNCOVERED = "uncovered"    # Some required assets remain unidentified.


class SubGoal(BaseModel):
    kind: Literal["metric", "dimension"]
    name: str
    status: GoalStatus
    reason: str
    rule_id: str = ""                                    # Record the evidence supporting the classification.
    asset_ids: list[str] = Field(default_factory=list)   # Assets identified by knowledge or confirmation.


class CoverageUnit(BaseModel):
    """A metric-channel pair and its prior coverage status."""

    caliber: str               # Metric definition.
    channel: str               # Retrieval channel.
    covered: bool = False
    evidence: str = ""         # Source of prior coverage.

    @property
    def key(self) -> str:
        return f"{self.caliber}×{self.channel}"


class WorkflowNode(BaseModel):
    id: str
    role: str                    # Registered role name.
    subtask: str                 # Subtask assigned to the node.
    params: dict = Field(default_factory=dict)
    phase: Literal["recall", "select"] = "recall"
    channels: list[str] = Field(default_factory=list)  # Retrieval channels used by this node.
    targets: list[str] = Field(default_factory=list)   # An empty assignment covers all metrics.

    check_combination: bool = False  # Contribute evidence on grain or keys for the parent requirement.
    check_metrics: list[str] = Field(default_factory=list)  # Requirement leaves this agent verifies.
    check_dimensions: list[str] | None = None  # None inherits contract dimensions; [] opts out.


class WorkflowEdge(BaseModel):
    src: str
    dst: str
    kind: EdgeKind = EdgeKind.DEP


class RequirementNode(BaseModel):
    id: str
    parent: str | None = None
    kind: Literal["root", "view", "leaf"]
    label: str
    relation: str = ""
    axis: str = ""
    basis: str = ""
    metric: str = ""
    covered: bool = False
    evidence: str = ""
    asset_ids: list[str] = Field(default_factory=list)


class WorkflowGraph(BaseModel):
    requirement_owners: dict[str, str] | None = None
    nodes: list[WorkflowNode]
    edges: list[WorkflowEdge] = Field(default_factory=list)

    def layers(self) -> list[list[str]]:
        """Topological layers of independent nodes. Cycles invalidate the graph."""
        ids = {n.id for n in self.nodes}
        indeg = {i: 0 for i in ids}
        out: dict[str, list[str]] = {i: [] for i in ids}
        for e in self.edges:
            if e.src not in ids or e.dst not in ids:
                raise ContractValidationError("s3_planning", f"edge references unknown node: {e.src}->{e.dst}")
            indeg[e.dst] += 1
            out[e.src].append(e.dst)
        layers: list[list[str]] = []
        frontier = sorted(i for i, d in indeg.items() if d == 0)
        seen = 0
        while frontier:
            layers.append(frontier)
            seen += len(frontier)
            nxt: list[str] = []
            for u in frontier:
                for v in out[u]:
                    indeg[v] -= 1
                    if indeg[v] == 0:
                        nxt.append(v)
            frontier = sorted(nxt)
        if seen != len(ids):
            raise ContractValidationError("s3_planning", "workflow graph has a cycle")
        return layers

    def max_width(self) -> int:
        return max((len(l) for l in self.layers()), default=0)

    def predecessors(self, node_id: str) -> list[str]:
        return [e.src for e in self.edges if e.dst == node_id]


class NodeSchedule(BaseModel):
    """Schedule nodes at their earliest possible start given their workload and dependencies."""

    id: str
    start: int
    end: int
    duration: int
    covers: list[str] = Field(default_factory=list)   # New residual coverage units supplied by the node.


class CandidateWorkflow(BaseModel):
    name: str
    graph: WorkflowGraph
    source: Literal["rule", "llm", "custom"] = "rule"
    score: float = 0.0
    # Record normalized terms and raw values for reproducible scoring.
    score_breakdown: dict[str, float] = Field(default_factory=dict)
    schedule: list[NodeSchedule] = Field(default_factory=list)
    covered_pairs: list[str] = Field(default_factory=list)              # Residual coverage units served by this graph.
    feasible: bool = True
    violations: list[str] = Field(default_factory=list)                 # Constraint violations are reported separately from the score.
    rationale: str = ""


class PlanContext(BaseModel):
    """Inputs required to reproduce graph feasibility and scoring."""

    metrics: list[str] = Field(default_factory=list)                    # Requested metrics.
    dimensions: list[str] = Field(default_factory=list)
    domain: str | None = None
    channels: list[str] = Field(default_factory=list)                   # Coverage grid over metrics and channels.
    units: list[CoverageUnit] = Field(default_factory=list)             # Prior coverage is the subset already supported by evidence.
    required_dims: list[str] = Field(default_factory=list)              # Selection dimensions that still need a provider.
    satisfied_dims: list[str] = Field(default_factory=list)             # Selection criteria already supported by retrieved knowledge.
    max_parallel: int = 4                                               # Requested maximum concurrency.
    w_coverage: float = 0.6                                             # Coverage weight.
    w_parallel: float = 0.2                                             # Parallelism weight.
    w_cost: float = 0.2                                                 # Agent-cost weight.
    role_channels: dict[str, list[str]] = Field(default_factory=dict)   # Retrieval channels per role.
    role_dims: dict[str, list[str]] = Field(default_factory=dict)       # Selection criteria supported by each role.
    role_limits: dict[str, int] = Field(default_factory=dict)           # Per-role concurrency limits.
    role_phase: dict[str, str] = Field(default_factory=dict)

    def pending_units(self) -> list[CoverageUnit]:
        """R′ = R \\ C₀"""
        return [u for u in self.units if not u.covered]


class PlanningResult(BaseModel):
    requirements: list[RequirementNode] = Field(default_factory=list)
    chosen: CandidateWorkflow
    candidates: list[CandidateWorkflow] = Field(default_factory=list)   # Include infeasible graphs with their violations.
    max_parallel: int = 4
    mode: Literal["execute", "select_only", "recall_and_select"] = "recall_and_select"
    level: EntryLevel = EntryLevel.L2                                   # One entry level for the task.
    level_rule_id: str = ""
    level_reason: str = ""
    level_basis: list[str] = Field(default_factory=list)                # Subgoals that determined the entry level.
    sub_goals: list[SubGoal] = Field(default_factory=list)              # Coverage evidence for each subgoal.
    known_assets: list[str] = Field(default_factory=list)               # Known assets that can be materialized without a new search.
    context: PlanContext = Field(default_factory=PlanContext)
    recall_params: dict = Field(default_factory=dict)                   # Intent-derived retrieval parameters.
    degraded: bool = False                                              # Fallback to the best coverage if no graph is feasible.
    llm_used: bool = False
    notes: list[str] = Field(default_factory=list)
