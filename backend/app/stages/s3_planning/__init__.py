"""Classify the request, generate candidate workflows and score the feasible candidates."""
from __future__ import annotations

from collections import Counter, defaultdict

from ...requirement_tree import scope_team
from ...llm_client import NullLLM
from ...roles import list_role_specs
from ...schemas.workflow import CandidateWorkflow, EntryLevel, GoalStatus, RequirementNode, WorkflowNode, PlanContext, PlanningResult, WorkflowGraph
from ...services.recall_channels import intent_to_params
from ..base import RunContext, Stage
from .agent import PlanningAgent
from .candidates import generate_candidates, pick_top
from .context import build_plan_context
from .level_agent import LevelAgent
from .levels import finalize_grade, rule_goals
from .scorer import evaluate, pick_best, rank_candidates

BLOCKED_DIM_VALUE_DOMAINS = {"resource_cost", "overseas"}      # Skip value resolution for domains outside the value catalog.


MODE_BY_LEVEL = {EntryLevel.L0: "execute", EntryLevel.L1: "select_only", EntryLevel.L2: "recall_and_select"}


class PlanningStage(Stage[PlanningResult]):
    name = "stage3_planning"

    async def run(self, ctx: RunContext) -> PlanningResult:
        assert ctx.contract is not None, "planning requires contract"
        s, c = ctx.deps.settings, ctx.contract
        a_max = max(1, min(16, int(ctx.max_parallel or s.MAX_PARALLEL_AGENTS)))
        notes: list[str] = []
        llm_used = False
        goals = rule_goals(c, ctx.preinjection, confirmed=ctx.confirmed_assets, require_bi=s.PLANNER_REQUIRE_BI_ASSET)
        if s.PLANNER_LLM_LEVEL_ENABLED:
            # The model assesses subgoals; the task-level decision is deterministic.
            llm_goals = await LevelAgent(ctx.deps.llm).regrade(c, ctx.preinjection, goals, confirmed=ctx.confirmed_assets, require_bi=s.PLANNER_REQUIRE_BI_ASSET)
            if llm_goals is None:
                if not isinstance(ctx.deps.llm, NullLLM):
                    notes.append("Entry level: LLM grading failed; fell back to rules")
            else:
                goals, llm_used = llm_goals, True
                notes.append("Entry level: sub-goal coverage graded by the LLM; the task level is aggregated deterministically")
        grade = finalize_grade(goals)
        goals, known = grade.goals, grade.known_assets
        specs = list_role_specs()
        by_name = {sp.name: sp for sp in specs}
        pc = build_plan_context(c, ctx.preinjection, grade, max_parallel=a_max, w_coverage=s.PLANNER_W_COVERAGE, w_parallel=s.PLANNER_W_PARALLEL, w_cost=s.PLANNER_W_COST, specs=specs)
        mode = MODE_BY_LEVEL[grade.level]
        domain = c.intent.domain if c.intent else None
        dim_resolve = bool(c.intent and c.intent.dim_terms and domain not in BLOCKED_DIM_VALUE_DOMAINS
                           and any(g.kind == "dimension" and g.status == GoalStatus.UNCOVERED for g in goals))
        if mode == "execute":
            # At level zero, selection handles grain, access and freshness without an agent call.
            pc = pc.model_copy(update={"satisfied_dims": pc.satisfied_dims + pc.required_dims, "required_dims": []})
            cands = [evaluate(WorkflowGraph(nodes=[]), pc, name="direct_execute", rationale="Entry level L0: no recall, no verification, straight to execution (Phases 4-5 only materialise known assets and apply the permission filter)")]
        else:
            allc = [evaluate(r.graph, pc, name=r.name, rationale=r.rationale) for r in generate_candidates(pc, by_name, dim_resolve=dim_resolve)]
            cands = pick_top(rank_candidates(allc), s.PLANNER_NUM_CANDIDATES)
            rules = cands
            extra = await PlanningAgent(ctx.deps.llm).propose(pc, by_name, limit=s.PLANNER_LLM_EXTRA, taken_names={r.name for r in rules})
            llm_used = llm_used or bool(extra)
            cands += [evaluate(x.graph, pc, name=x.name, source="llm", rationale=x.rationale) for x in extra]
        ranked = rank_candidates(cands)
        chosen = pick_best(cands)
        degraded = chosen is None
        if degraded:
            chosen = ranked[0]
            notes.append("No candidate satisfied every feasibility constraint; fell back to the one with the fewest violations: " + "; ".join(chosen.violations))
        return PlanningResult(
            chosen=chosen, candidates=ranked, max_parallel=a_max, mode=mode, level=grade.level, level_rule_id=grade.rule_id, level_reason=grade.reason, level_basis=grade.basis, sub_goals=goals, known_assets=known, context=pc,  # type: ignore[arg-type]
            recall_params=intent_to_params(c.intent) if c.intent else {}, degraded=degraded, llm_used=llm_used, notes=notes,
        )


def evaluate_team(tree: list[RequirementNode], graph: WorkflowGraph, pc: PlanContext, name: str) -> CandidateWorkflow:
    """Score the dependent gap checks, serializing work assigned to the same member."""
    scope_team(tree, graph, pc.role_limits)
    owners = graph.requirement_owners or {}
    available, finished = {}, {}
    for t in reversed(tree):
        if t.covered:
            continue
        owner = owners[t.id]
        ready = max((finished.get(c.id, 0) for c in tree if c.parent == t.id), default=0)
        finished[t.id] = max(ready, available.get(owner, 0)) + 1
        available[owner] = finished[t.id]
    work, span, size = len(owners), max(finished.values(), default=0), len(graph.nodes)
    parallel = (work - span) / max(1, work - 1)
    cost = size / max(1, work)
    feasible = size <= pc.max_parallel
    return CandidateWorkflow(name=name, graph=graph, source="custom" if name == "custom" else "rule",
                             score=round(pc.w_coverage + pc.w_parallel * parallel - pc.w_cost * cost, 6),
                             feasible=feasible, violations=[] if feasible else ["Team exceeds Max agents."],
                             score_breakdown=dict(agents=size, work=work, makespan=span, cost=cost, parallelism=parallel))


def _gap_roles(plan: PlanningResult, tree: list[RequirementNode]) -> dict[str, str]:
    """Match each open node to the evidence it needs, from the leaves upward."""
    goals = {g.name.casefold(): g for g in plan.sub_goals if g.kind == "metric"}
    children = defaultdict(list)
    for task in tree:
        children[task.parent].append(task)
    roles = {}
    for task in reversed(tree):
        if task.covered:
            continue
        if task.kind == "leaf":
            metric = goals.get(task.metric.casefold())
            if metric and metric.status == GoalStatus.DOUBTFUL and metric.asset_ids:
                role = "caliber_lookup"
            else:
                role = "bi_asset_discovery"
        elif len(children[task.id]) == 1:
            role = roles.get(children[task.id][0].id, "omni_discovery")
        elif task.axis or all(child.kind == "view" for child in children[task.id]):
            role = "lineage_discovery"  # Align child assets on their grouping keys.
        else:
            role = "omni_discovery"  # Assemble independent views across channels.
        roles[task.id] = role
    return roles


def team_options(plan: PlanningResult, max_agents: int, tree: list[RequirementNode]) -> PlanningResult:
    pc = plan.context.model_copy(update={"max_parallel": max_agents})
    roles = _gap_roles(plan, tree)
    gaps = [t for t in tree if t.id in roles]
    generalist = "omni_discovery"
    demand = Counter(roles.values())
    specialists = [r for r, _ in demand.most_common() if r != generalist]
    choices = []
    rosters = set()

    def add_team(available: list[str]) -> None:
        if not available or len(available) > min(max_agents, len(gaps)):
            return
        assignments = {}
        for task in gaps:
            preferred = roles[task.id]
            if preferred in available:
                assignments[task.id] = preferred
            elif generalist in available:
                assignments[task.id] = generalist
            else:
                return
        used = tuple(r for r in available if r in assignments.values())
        signature = frozenset(used)
        if signature in rosters:
            return
        rosters.add(signature)
        nodes = [WorkflowNode(id=f"analyst-{i}", role=r, subtask="", channels=list(pc.role_channels[r]))
                 for i, r in enumerate(used, 1)]
        ids = {n.role: n.id for n in nodes}
        graph = WorkflowGraph(nodes=nodes, requirement_owners={t: ids[r] for t, r in assignments.items()})
        choices.append(evaluate_team(tree, graph, pc, "team_" + "_".join(used)))

    if gaps:
        add_team([generalist])
        # A dedicated team can handle every gap if all required skills fit.
        add_team(list(dict.fromkeys(roles.values())))
        for specialist in specialists:
            if len(choices) == 3:
                break
            add_team([specialist, generalist])
        if len(choices) < 3 and len(specialists) >= 2:
            add_team([*specialists[:2], generalist])
    if not gaps:
        choices.append(evaluate_team(tree, WorkflowGraph(nodes=[], requirement_owners={}), pc, "direct_execute"))
    choices = rank_candidates(choices)
    known = sorted({a for t in tree if t.covered for a in t.asset_ids})
    return plan.model_copy(update={"requirements": tree, "context": pc, "max_parallel": max_agents,
                                   "candidates": choices, "chosen": choices[0], "degraded": False,
                                   "known_assets": known, "mode": "recall_and_select" if gaps else "execute",
                                   "level": EntryLevel.L2 if gaps else EntryLevel.L0})


def evaluate_custom(pc: PlanContext, graph: WorkflowGraph) -> CandidateWorkflow:
    """Apply the planner's feasibility checks and scoring to a user-defined graph."""
    return evaluate(graph, pc, name="custom", source="custom", rationale="User-defined workflow")
