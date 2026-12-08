"""Derive follow-up needs from relationships identified during retrieval."""
from __future__ import annotations

from typing import TYPE_CHECKING

from ..schemas.collab import EvidenceCard, Need

if TYPE_CHECKING:  # pragma: no cover
    from .hub import CollabHub

DEFAULT_ASSET_TYPE = {"assets": "dataset", "lineage": "table", "caliber": "knowledge", "dimension": "table"}


def _label(a) -> str:
    return (a.name or a.asset_id).strip()


def _resolved(hub: "CollabHub", asset_id: str) -> bool:
    """Check whether the candidate pool already contains adequate partition and grain metadata."""
    a = hub.board.pool.get(asset_id)
    return a is not None and bool(a.meta.grain) and bool(a.meta.partition_latest)


def follow_ups(hub: "CollabHub", card: EvidenceCard, need: Need) -> list[Need]:
    """Derive follow-up requests from one card; the hub handles routing and budgets."""
    fan = hub.settings.COLLAB_HANDOFF_FANOUT
    domains = need.domains or hub.env.domains
    hop = need.hop + 1
    subj = need.subject.casefold()

    def mk(kind: str, subject: str, hints: list[str], gap: str, goal: str = "") -> Need:
        return Need(kind=kind, subject=subject.strip(), domains=list(domains), asset_type=DEFAULT_ASSET_TYPE[kind],  # type: ignore[arg-type]
                    hint_assets=list(dict.fromkeys(hints)), via=card.key, hop=hop,
                    goal=goal or need.goal or need.subject, gap=gap)

    def needs_definition(asset):
        from ..roles.metric_scope import names_goal
        from ..schemas.knowledge import KnowledgeKind
        grain = {"hour": 0, "day": 1, "week": 2, "month": 3}
        wanted = hub.env.contract.grain.value
        if wanted in grain and asset.meta.grain in grain and grain[asset.meta.grain] > grain[wanted]:
            return False
        return not any(k.kind == KnowledgeKind.METRIC_DEF and asset.asset_id in k.asset_ids
                       and k.consistency != "possible_inconsistent" and names_goal(k, need.goal or need.subject)
                       for k in hub.knowledge_for(card.author))

    out: list[Need] = []
    if card.kind == "caliber":
        requested = {str(m).casefold(): str(m) for m in hub.env.contract.metrics.value or []}
        requested.update({t.casefold(): t for agent in hub.agents.values() for t in agent.targets})
        for part, source in list(card.missing_inputs.items())[:fan]:
            ids = [a for e in card.entities if e.name.casefold() == part.casefold() for a in e.asset_ids]
            gap = f"{need.goal or need.subject}: missing formula input {part} ({source})"
            owner = requested.get(part.casefold(), "")
            out += [mk("assets", part, ids, gap, owner), mk("lineage", part, ids, gap, owner)]
    elif card.kind == "lineage":
        found = sorted((a for a in hub.board.assets_of(card) if a.asset_id not in card.seeds), key=lambda a: (-a.retrieval_score, a.asset_id))[:fan]
        for a in found:
            if not _resolved(hub, a.asset_id):                  # Skip BI resolution when an asset already has complete metadata.
                out.append(mk("assets", _label(a), [a.asset_id], "missing asset metadata"))
            if needs_definition(a):
                out.append(mk("caliber", _label(a), [a.asset_id], "verify candidate metric definition"))
    elif card.kind == "assets":
        for a in sorted(hub.board.assets_of(card), key=lambda a: (-a.retrieval_score, a.asset_id))[:1]:
            if needs_definition(a):
                out.append(mk("caliber", _label(a), [a.asset_id], "verify candidate metric definition"))
    return [n for n in out if n.subject and not (n.kind == card.kind and n.subject.casefold() == subj)]
