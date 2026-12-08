"""Assign one entry level from the least certain metric or dimension in the task."""
from __future__ import annotations

from dataclasses import dataclass, field

from ...schemas.knowledge import KnowledgeItem, KnowledgeKind, PreInjectionResult
from ...schemas.task import TaskContract, ValueSource
from ...schemas.workflow import EntryLevel, GoalStatus, SubGoal

BI_PREFIXES = ("dataset:", "chart:", "dashboard:", "metric:")
TABLE_PREFIXES = ("hive_table:", "table:")


def asset_kind(asset_id: str) -> str:
    """Classify the source asset associated with a coverage unit."""
    a = (asset_id or "").lower()
    if a.startswith(BI_PREFIXES):
        return "bi_dataset"
    if a.startswith(TABLE_PREFIXES) or "." in a:
        return "detail_table"
    return "bi_dataset"


def mentions(item: KnowledgeItem, name: str) -> bool:
    n = name.strip().casefold()
    if not n:
        return False
    if n == item.title.strip().casefold() or n in {t.strip().casefold() for t in item.terms}:
        return True
    return len(n) >= 2 and n in f"{item.title} {item.content}".casefold()


def metric_names(contract: TaskContract) -> list[str]:
    ms = [str(m) for m in (contract.metrics.value or [])]
    return ms or [contract.query]            # Use the full question as the subgoal when no metric is explicit.


def required_asset_types(contract: TaskContract, *, require_bi: bool = False) -> list[str]:
    """Determine which source types count as identified assets in the current configuration."""
    return ["bi_dataset"] if require_bi else []


def _injected(pre: PreInjectionResult | None) -> list[KnowledgeItem]:
    return list(pre.injected) if pre else []


def known_assets_for(metric: str, pre: PreInjectionResult | None) -> list[str]:
    out: list[str] = []
    for it in _injected(pre):
        if it.kind != KnowledgeKind.DIMENSION and mentions(it, metric):
            out += [a for a in it.asset_ids if a not in out]
    return out


def caliber_state(metric: str, contract: TaskContract, pre: PreInjectionResult | None) -> str:
    """Classify definition evidence as consistent, doubtful or absent."""
    if contract.caliber.source == ValueSource.USER and contract.caliber.value:
        return "ok"
    n = metric.strip().casefold()
    defs = [it for it in _injected(pre) if it.kind == KnowledgeKind.METRIC_DEF and mentions(it, metric)]
    conflict = any(d.reason == "conflict" and n and (n in d.title.casefold() or d.title.casefold() in n) for d in (pre.dropped if pre else []))
    if conflict or any(it.consistency == "possible_inconsistent" for it in _injected(pre) if mentions(it, metric)):
        return "doubt"
    return "ok" if defs else "none"


def _goal(kind: str, name: str, status: GoalStatus, rule_id: str, reason: str, assets: list[str] | None = None) -> SubGoal:
    return SubGoal(kind=kind, name=name, status=status, rule_id=rule_id, reason=reason, asset_ids=list(assets or []))  # type: ignore[arg-type]


def _grade_metric(metric: str, contract: TaskContract, pre: PreInjectionResult | None, confirmed: dict[str, list[str]], require_bi: bool = False) -> SubGoal:
    sess = [a for a in (confirmed or {}).get(metric, []) if a]
    if sess:
        return _goal("metric", metric, GoalStatus.COVERED, "goal.covered.session_confirmed", f"Assets confirmed in this session: {sess}", sess)
    known = known_assets_for(metric, pre)
    if not known:
        return _goal("metric", metric, GoalStatus.UNCOVERED, "goal.uncovered.no_knowledge", "No asset was identified in the retrieved knowledge.")
    have = {asset_kind(a) for a in known}
    missing = [t for t in required_asset_types(contract, require_bi=require_bi) if t not in have]
    if missing:
        return _goal("metric", metric, GoalStatus.UNCOVERED, "goal.uncovered.incomplete_assets", f"Retrieved knowledge identifies {known}, but the required asset types {missing} are missing.", known)
    state = caliber_state(metric, contract, pre)
    if state == "ok":
        return _goal("metric", metric, GoalStatus.COVERED, "goal.covered.knowledge_assets", f"Retrieved knowledge identifies {known} and the definitions agree.", known)
    why = "definitions conflict" if state == "doubt" else "no evidence for the metric definition"
    return _goal("metric", metric, GoalStatus.DOUBTFUL, "goal.doubtful.caliber_doubt" if state == "doubt" else "goal.doubtful.no_caliber_evidence",
                 f"Retrieved knowledge identifies {known}, but {why}.", known)


def _grade_dimension(dim: str, pre: PreInjectionResult | None) -> SubGoal:
    hits = [it for it in _injected(pre) if it.kind in (KnowledgeKind.DIMENSION, KnowledgeKind.ASSET_META) and mentions(it, dim)]
    bound = [a for it in hits for a in it.asset_ids]
    if bound:
        return _goal("dimension", dim, GoalStatus.COVERED, "goal.covered.dim_bound", "Retrieved knowledge links this dimension to an asset field.", list(dict.fromkeys(bound)))
    if hits:
        return _goal("dimension", dim, GoalStatus.DOUBTFUL, "goal.doubtful.dim_unbound", "Retrieved knowledge defines the dimension without linking it to an asset.")
    return _goal("dimension", dim, GoalStatus.UNCOVERED, "goal.uncovered.dim_unknown", "No retrieved knowledge covers this dimension.")


@dataclass
class TaskGrade:
    goals: list[SubGoal]
    level: EntryLevel
    rule_id: str
    reason: str
    basis: list[str]
    known_assets: list[str] = field(default_factory=list)    # Materialize assets already known at levels zero and one.


def assess_level(goals: list[SubGoal]) -> tuple[EntryLevel, str, str, list[str]]:
    """Aggregate subgoal coverage into a level, decision rule and explanation."""
    names = lambda st: [g.name for g in goals if g.status == st]
    unc, dbt = names(GoalStatus.UNCOVERED), names(GoalStatus.DOUBTFUL)
    if unc:
        why = "; ".join(f"{g.name}: {g.reason}" for g in goals if g.status == GoalStatus.UNCOVERED)
        return EntryLevel.L2, "level.l2.uncovered_goals", f"Retrieved knowledge does not cover {', '.join(unc)} ({why}). Run retrieval and selection.", unc
    if dbt:
        why = "; ".join(f"{g.name}: {g.reason}" for g in goals if g.status == GoalStatus.DOUBTFUL)
        return EntryLevel.L1, "level.l1.doubtful_goals", f"Definitions need verification for {', '.join(dbt)} ({why}). Proceed directly to selection with corroboration.", dbt
    metrics = [g for g in goals if g.kind == "metric"]
    sess = bool(metrics) and all(g.rule_id == "goal.covered.session_confirmed" for g in metrics)
    return (EntryLevel.L0, "level.l0.session_confirmed" if sess else "level.l0.all_covered",
            "Previously confirmed assets cover every metric. Proceed to execution." if sess else "Retrieved knowledge covers every subgoal with consistent definitions. Proceed to execution.", [g.name for g in goals])


def rule_goals(contract: TaskContract, pre: PreInjectionResult | None, *, confirmed: dict[str, list[str]] | None = None, require_bi: bool = False) -> list[SubGoal]:
    """Determine per-subgoal coverage from the available evidence."""
    goals = [_grade_metric(m, contract, pre, confirmed or {}, require_bi) for m in metric_names(contract)]
    goals += [_grade_dimension(str(d), pre) for d in (contract.dimensions.value or [])]
    return goals


def finalize_grade(goals: list[SubGoal]) -> TaskGrade:
    """Combine subgoal assessments into one entry level and a set of known assets."""
    level, rule_id, reason, basis = assess_level(goals)
    known: list[str] = []
    if level != EntryLevel.L2:                  # At level two, known assets seed lineage; all metrics still require retrieval.
        for g in goals:
            if g.kind == "metric":
                known += [a for a in g.asset_ids if a not in known]
    return TaskGrade(goals=goals, level=level, rule_id=rule_id, reason=reason, basis=basis, known_assets=known)


def grade_task(contract: TaskContract, pre: PreInjectionResult | None, *, confirmed: dict[str, list[str]] | None = None, require_bi: bool = False) -> TaskGrade:
    return finalize_grade(rule_goals(contract, pre, confirmed=confirmed, require_bi=require_bi))
