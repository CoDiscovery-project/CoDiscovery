"""Scope definition evidence to the metric being verified, and recognize explicit formula inputs."""
import re

from ..schemas.knowledge import KnowledgeKind


def names_goal(item, goal):
    name = goal.strip().casefold()
    return name == item.title.strip().casefold() or name in {t.strip().casefold() for t in item.terms}


def formula_inputs(item):
    if item.kind != KnowledgeKind.METRIC_DEF:
        return []
    # Only a formula, never an arbitrary mention in the surrounding prose.
    rhs = re.search(r"[==]\s*([\w]+(?:\s*[/+*÷×-]\s*[\w]+)+)\s*(?:$|[.;; .])", item.content)
    return [t for t in re.findall(r"\w+", rhs[1]) if not t.isdecimal()] if rhs else []


def scope_items(items, goal, subject, hints, candidate_fields=(), requested=()):
    targets = {a.casefold() for a in hints}
    other_goals = {str(m).casefold() for m in requested} - {goal.casefold(), subject.casefold()}
    scoped = []
    for item in items:
        ids = [a for a in item.asset_ids if a.casefold() in targets]
        if item.kind == KnowledgeKind.METRIC_DEF and item.title.casefold() in other_goals:
            continue
        named = names_goal(item, goal) or names_goal(item, subject)
        if hints:
            variant = (item.kind == KnowledgeKind.METRIC_DEF and item.title.casefold() in candidate_fields
                       and re.search(r"(?<![a-z0-9_])" + re.escape(goal) + r"(?![a-z0-9_])", item.content, re.I))
            if ids and (named or variant or item.kind == KnowledgeKind.ASSET_META):
                scoped.append(item.model_copy(update={"asset_ids": ids}))
        elif named:
            scoped.append(item)
    selected = {a for item in scoped for a in item.asset_ids}
    for item in items:
        if item.kind == KnowledgeKind.DIMENSION and item not in scoped:
            ids = [a for a in item.asset_ids if a in selected]
            if ids:
                scoped.append(item.model_copy(update={"asset_ids": ids}))
    return scoped
