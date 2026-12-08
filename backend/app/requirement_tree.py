"""Build analytical requirements from the current contract and grade the selected knowledge bottom-up."""
import re
from collections import defaultdict
from collections.abc import Collection

from .schemas.knowledge import KnowledgeItem, KnowledgeKind, PreInjectionResult
from .schemas.recall import CandidateAsset
from .schemas.task import TaskContract
from .schemas.workflow import RequirementNode, WorkflowEdge, WorkflowGraph

GRAIN_WORDS = {
    "day": ("day", "daily", "by day"), "week": ("week", "weekly", "by week"),
    "month": ("month", "monthly", "by month"), "hour": ("hour", "hourly", "by hour"),
}


def _mentions(text: str, value: str) -> bool:
    return bool(value and re.search(r"(?<![a-z0-9_])" + re.escape(value) + r"(?![a-z0-9_])", text, re.I))


def _window_supported(period: str, docs: list[KnowledgeItem]) -> bool:
    if not period:
        return True
    requested = re.fullmatch(r"last_(\d+)_days", period)
    for d in docs:
        if d.kind not in (KnowledgeKind.PAIR, KnowledgeKind.ASSET_META) or len(d.asset_ids) != 1:
            continue
        text = (d.title + " " + d.content).lower().replace("_", " ")
        if _mentions(text, period.replace("_", " ")):
            return True
        windows = re.findall(r"(?:last|past)\s+(\d+)\s+days?", text)
        if requested and any(int(days) >= int(requested[1]) for days in windows):
            return True
    return False


def _leaf_assets(task: RequirementNode, contract: TaskContract, items: list[KnowledgeItem]) -> list[str]:
    """Require metric and usable temporal/grouping metadata tied to the same asset."""
    by_asset = defaultdict(list)
    for item in items:
        if item.consistency == "none":
            for aid in item.asset_ids:
                by_asset[aid].append(item)
    hits = []
    for aid, docs in by_asset.items():
        if not any(_mentions(" ".join([d.title, *d.terms]), task.metric) for d in docs):
            continue
        if not _window_supported(str(contract.time_range.value or ""), docs):
            continue
        for d in docs:
            if d.kind not in (KnowledgeKind.ASSET_META, KnowledgeKind.PAIR):
                continue
            evidence = d.title + " " + d.content
            if any(str(f).casefold() not in evidence.casefold() for f in contract.filters.value or []):
                continue
            if task.basis == "grain":
                grain = GRAIN_WORDS.get(task.axis, (task.axis,))
                # A multi-asset history entry cannot establish the grain of each component.
                if len(d.asset_ids) == 1 and any(_mentions(evidence, word) for word in grain):
                    hits.append(aid)
                    break
            elif task.basis == "dimension":
                # A daily/monthly slice alone does not establish a whole-period breakdown
                # for non-additive measures such as distinct users or a ratio.
                period = str(contract.time_range.value or "").replace("_", " ")
                if (len(d.asset_ids) == 1 and _mentions(evidence, task.axis) and _mentions(evidence, task.metric)
                        and period and period.casefold() in evidence.replace("_", " ").casefold()):
                    hits.append(aid)
                    break
    return sorted(hits)


def build_requirements(contract: TaskContract, pre: PreInjectionResult | None) -> list[RequirementNode]:
    metrics = list(dict.fromkeys(contract.metrics.value or [contract.query]))
    axes = [(name, "dimension") for name in dict.fromkeys(contract.dimensions.value or [])]
    grain = contract.grain.value
    if grain and all(name != grain for name, _ in axes):
        axes.append((grain, "grain"))
    axes = axes or [("", "total")]
    period = str(contract.time_range.value or "Requested period").replace("_", " ").capitalize()
    root = RequirementNode(id="root", kind="root", label=contract.query)
    tree = [root]
    items = pre.injected if pre else []
    for i, (axis, basis) in enumerate(axes):
        by = f"by {axis}" if axis else "for the period"
        parent = root
        if len(axes) > 1 and len(metrics) > 1:
            parent = RequirementNode(id=f"view-{i}", parent=root.id, kind="view", axis=axis,
                                     basis=basis, label=f"Metrics {by}")
            tree.append(parent)
        if parent is not root or len(axes) == 1:
            parent.axis, parent.basis = axis, basis
            parent.relation = f"Align the metric results {by}." if len(metrics) > 1 else "Use the result of the requested metric."
        else:
            root.relation = "Return the requested views separately for the same time range."
        for j, metric in enumerate(metrics):
            leaf = RequirementNode(id=f"view-{i}-metric-{j}", parent=parent.id, kind="leaf", axis=axis,
                                   basis=basis, metric=metric, label=f"{period} · {metric} {by}")
            if contract.filters.value:
                leaf.label += " · " + ", ".join(map(str, contract.filters.value))
            leaf.asset_ids = _leaf_assets(leaf, contract, items)
            leaf.covered = bool(leaf.asset_ids)
            leaf.evidence = ("Matching asset in selected knowledge" if leaf.covered
                             else "Find an asset for this metric, grouping and time range.")
            tree.append(leaf)
    root.relation = root.relation or "Return the requested views separately for the same time range."
    for task in reversed(tree):
        if task.kind == "leaf":
            continue
        children = [t for t in tree if t.parent == task.id]
        all_ready = all(t.covered for t in children)
        common = set.intersection(*(set(t.asset_ids) for t in children))
        independent = task is root and len(axes) > 1
        task.covered = all_ready and (independent or bool(common))
        if task.covered:
            task.asset_ids = sorted({a for t in children for a in t.asset_ids} if independent else common)
            task.evidence = "The requested views can be returned independently." if independent else "Child results share a verified source."
        else:
            task.evidence = ("Resolve the missing child requirements." if not all_ready
                             else "Verify compatible grouping keys across the child assets.")
    return tree


def combination_sources(node: RequirementNode, children: list[set[str]], assets: dict[str, CandidateAsset]) -> set[str]:
    if not children or not all(children):
        return set()
    if not node.axis or len(children) == 1:
        return set.union(*children)
    common = set.intersection(*children)
    if common:
        return common
    # Separate assets need a unique key at the requested grain on both sides.
    compatible = []
    for ids in children:
        keyed = set()
        for aid in ids:
            asset = assets.get(aid)
            if not asset or len(asset.meta.primary_keys) != 1:
                continue
            key = asset.meta.primary_keys[0]
            if node.axis.casefold() in (key.casefold(), asset.meta.field_aliases.get(key, "").casefold()):
                keyed.add(aid)
            elif node.basis == "grain" and asset.meta.grain == node.axis and key == asset.meta.partition_field:
                keyed.add(aid)
        if not keyed:
            return set()
        compatible.append(keyed)
    return set.union(*compatible)


def validate_owners(tree: list[RequirementNode], graph: WorkflowGraph, roles: Collection[str]) -> bool:
    gaps = {t.id for t in tree if not t.covered}
    owners = graph.requirement_owners
    ids = {n.id for n in graph.nodes}
    return (owners is not None and set(owners) == gaps and len(ids) == len(graph.nodes)
            and all(n.role in roles for n in graph.nodes) and set(owners.values()) <= ids)


def scope_team(tree: list[RequirementNode], graph: WorkflowGraph, role_limits: dict[str, int]) -> None:
    """Recompute the retrieval scope from assignments, including descendants needed for verification."""
    metrics = defaultdict(set)
    assigned = defaultdict(list)
    for t in reversed(tree):
        if t.metric:
            metrics[t.id].add(t.metric)
        if t.parent:
            metrics[t.parent].update(metrics[t.id])
        owner = (graph.requirement_owners or {}).get(t.id)
        if owner:
            assigned[owner].append(t)
    graph.nodes = [n for n in graph.nodes if assigned[n.id]]
    by_role = defaultdict(list)
    graph.edges = []
    for n in graph.nodes:
        earlier = by_role[n.role]
        limit = role_limits[n.role]
        if len(earlier) >= limit:
            graph.edges.append(WorkflowEdge(src=earlier[-limit], dst=n.id))
        earlier.append(n.id)
        tasks = assigned[n.id]
        n.targets = sorted({metric for t in tasks for metric in metrics[t.id]})
        n.subtask = " / ".join(t.label for t in reversed(tasks))
