"""Run freshness, grain, dimension and corroboration checks within the retrieving role."""
from __future__ import annotations

from typing import TYPE_CHECKING

from ..asset_match import covered_dims, match_term
from ..schemas.collab import Need
from ..schemas.knowledge import CONSUMER_CHECKS
from ..schemas.recall import CandidateAsset, Evidence, EvidenceKind
from .base import new_evidence_id
from .retrieve import make_need

if TYPE_CHECKING:  # pragma: no cover
    from .base import Role, RoleContext


def _need(rc: "RoleContext", kind: str, subject: str, hints: list[str], via: str) -> Need:
    n = make_need(rc.hub, kind, subject)
    return n.model_copy(update={"hint_assets": list(dict.fromkeys(hints)), "via": via, "hop": 1,
                                "goal": rc.node.targets[0] if len(rc.node.targets) == 1 else subject, "gap": via})


def gather_candidates(rc: "RoleContext", metrics: list[str]) -> list[CandidateAsset]:
    seen: dict[str, CandidateAsset] = {}
    board = rc.hub.board
    for m in metrics:
        for kind in ("assets", "lineage", "caliber"):
            card = board.cards.get(f"{kind}:{m}")
            for a in (board.assets_of(card) if card is not None else []):
                seen.setdefault(a.asset_id, a)
    # A shared table is a lead for another owner only if its physical fields (or
    # catalog aliases) bind that owner's metric. A common dimension alone is insufficient.
    owned = {m.casefold() for m in metrics}
    for candidate in board.pool.items():
        names = {s.casefold() for s in [*candidate.meta.fields, *candidate.meta.field_aliases.values()] if s}
        if owned & names:
            seen.setdefault(candidate.asset_id, candidate)
    for rep in rc.upstream.values():                    # Outputs of dependencies include previously confirmed seed assets.
        for a in rep.candidates:
            seen.setdefault(a.asset_id, a)
    return list(seen.values())


async def inline_checks(role: "Role", rc: "RoleContext", metrics: list[str]) -> list[Evidence]:
    spec, hub = role.spec, rc.hub
    dims = set(spec.dims)
    do_fresh = "freshness" in dims
    dims_wanted = [str(d) for d in (rc.contract.dimensions.value or [])
                   if rc.node.check_dimensions is None or d in rc.node.check_dimensions]
    do_dim = bool(dims_wanted) and (rc.node.check_dimensions is not None or ("dim_coverage" in dims and "graph" in spec.channels))
    do_cross = "caliber" in dims and "knowledge" in spec.channels
    if not (do_fresh or do_dim or do_cross or rc.node.check_metrics or rc.node.check_combination):
        return []
    cands = gather_candidates(rc, metrics)
    evs: list[Evidence] = []
    notes: list[str] = []
    issues = 0
    needs: list[Need] = []

    if do_fresh:
        thin = [c for c in cands if not c.meta.partition_latest or not c.meta.grain]
        evs += [Evidence(id=new_evidence_id(), asset_id=c.asset_id, kind=EvidenceKind.FRESHNESS,
                         statement=f"{c.name}: latest partition {c.meta.partition_latest or 'unknown'}", value=c.meta.partition_latest,
                         role=spec.name, source="partition_meta", confidence=0.6 if c.meta.partition_latest else 0.2) for c in cands]
        needs += [_need(rc, "assets", c.name or c.asset_id, [c.asset_id], f"freshness:{c.asset_id}") for c in thin[:3]]
        issues += len(thin)
        notes.append(f"{len(thin)} missing partition meta" if thin else "partitions known")

    for metric in rc.node.check_metrics:
        if "bi" in spec.channels:
            evidence = gather_candidates(rc, [metric])
            matched = any(match_term(metric, "metric", c, hub.env.knowledge_of(CONSUMER_CHECKS))[0] for c in evidence)
            notes.append(f"metric {metric} field matched" if matched else f"metric {metric} field unverified")
            issues += int(not matched)
        if "knowledge" in spec.channels:
            card = hub.board.cards.get(f"caliber:{metric}")
            found = bool(card and not card.empty)
            notes.append(f"metric {metric} definition evidence " + ("found" if found else "missing"))
            issues += int(not found)

    if do_dim:
        dim_candidates = cands
        if rc.node.check_dimensions is not None and spec.channels in ({"bi"}, {"graph"}):
            kind, source = ("assets", "catalog assets") if "bi" in spec.channels else ("lineage", "lineage assets")
            scoped = {}
            for metric in metrics:
                card = hub.board.cards.get(f"{kind}:{metric}")
                if card is not None:
                    for asset in hub.board.assets_of(card):
                        scoped[asset.asset_id] = asset
            dim_candidates = list(scoped.values())
            notes.append(f"{source} for {', '.join(metrics)}")
        elif rc.node.check_dimensions is not None:
            dim_candidates = gather_candidates(rc, rc.contract.metrics.value or metrics)
        uncovered = list(dims_wanted)
        for c in dim_candidates:
            covered = covered_dims(c, dims_wanted, hub.env.knowledge_of(CONSUMER_CHECKS))             # Use the same field matching criteria as selection.
            uncovered = [d for d in uncovered if d not in covered]
            evs.append(Evidence(id=new_evidence_id(), asset_id=c.asset_id, kind=EvidenceKind.FIELD, statement=f"{c.name}: covered dimensions {covered or 'none'}",
                                value=covered, role=spec.name, source="bi_asset", confidence=0.6))
        miss = uncovered if dim_candidates or rc.node.check_dimensions is not None else []
        needs += [_need(rc, "lineage", d, [c.asset_id for c in dim_candidates[:3]], f"dimension:{d}") for d in miss if dim_candidates]
        issues += len(miss)
        notes.append(f"no candidate covers {', '.join(miss)}" if miss else "dimensions covered")

    if rc.node.check_combination:
        # Report the metadata visible to this participant. Matching column names
        # alone cannot establish join cardinality or guarantee a correct join.
        sources = gather_candidates(rc, metrics)
        for label, channel, kind in (("grain", "bi", EvidenceKind.GRAIN), ("key", "graph", EvidenceKind.FIELD)):
            if channel not in spec.channels:
                continue
            found = 0
            for asset in sources:
                value = asset.meta.grain if label == "grain" else asset.meta.primary_keys
                if value:
                    found += 1
                    evs.append(Evidence(id=new_evidence_id(), asset_id=asset.asset_id, kind=kind,
                                        statement=f"Combination {label} evidence for {asset.asset_id}: {value}", value=value,
                                        role=spec.name, source="catalog_metadata", confidence=0.7))
            notes.append(f"Combination {label} metadata available for {found}/{len(sources)} assets")
        if "graph" in spec.channels:
            notes.append("join cardinality unverified")

    if do_cross:
        top = sorted(cands, key=lambda c: c.retrieval_score, reverse=True)[:3]
        odd: set[str] = set()
        if len(top) < 2:
            evs += [Evidence(id=new_evidence_id(), asset_id=c.asset_id, kind=EvidenceKind.OTHER, statement="Only one candidate is available for cross-checking.",
                             role=spec.name, source="cross_check", confidence=0.2) for c in top]
        for i, a in enumerate(top):
            for b in top[i + 1:]:
                shared = sorted({f.lower() for f in a.meta.fields} & {f.lower() for f in b.meta.fields})
                if not shared:
                    odd |= {a.asset_id, b.asset_id}
                for x, y in ((a, b), (b, a)):
                    evs.append(Evidence(id=new_evidence_id(), asset_id=x.asset_id, kind=EvidenceKind.OTHER, statement=f"Fields shared with {y.name}: {shared or 'none'}",
                                        value=shared, role=spec.name, source="cross_check", confidence=0.7 if shared else 0.4))
        by_id = {c.asset_id: c for c in top}
        needs += [_need(rc, "caliber", by_id[i].name or i, [i], f"crosscheck:{i}") for i in sorted(odd)]
        issues += len(odd)
        notes.append(f"{len(odd)} share no fields" if odd else "consistent")

    sent = await hub.delegate(role.agent_id, needs)
    hub.report_check(role.agent_id, len(cands), issues, f"checked {len(cands)} · " + " · ".join(notes) + (" → handed off" if sent else ""))
    return evs
