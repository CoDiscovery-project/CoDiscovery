"""Normalize channel results into candidate assets and publish the associated evidence."""
from __future__ import annotations

from statistics import mean

from ..collab.hub import CollabHub
from ..schemas.collab import EvidenceCard, Need, new_card_id
from ..schemas.knowledge import KnowledgeKind
from ..schemas.recall import CandidateAsset, Evidence, EvidenceKind
from ..services.normalize import CH_BI, CH_KGRAPH, CH_KVEC, from_bi, from_graph, from_knowledge
from .base import new_evidence_id
from .metric_scope import formula_inputs, names_goal, scope_items
from .query import role_query

async def account_lineage(env):
    """Start both independent first-round graph views together. BI already covers chart/dataset assets."""
    import asyncio
    params = dict(env.recall_params, graph_sub_domain=[], seed_names=[])
    usage = env.deps.lineage.search("Daily advertiser-level spend, impression, click and conversion records", limit=30,
        cookie=env.cookie, params=dict(params, graph_comm=True, keywords=["professional account","ad account","advertiser","spend","impressions","clicks","conversions"]))
    billing = env.deps.lineage.search("Daily advertiser account transactions, spend statistics and advertising revenue reports", limit=30,
        cookie=env.cookie, params=dict(params, graph_comm=False, keywords=["advertiser","ad revenue","account transactions","spend","day"]))
    results = await asyncio.gather(usage, billing, return_exceptions=True)
    if all(isinstance(v, BaseException) for v in results):
        raise results[0]
    assets = {}
    for view, batch in zip(("delivery","billing"), results):
        if isinstance(batch,BaseException):
            if isinstance(batch,asyncio.CancelledError):
                raise batch
            continue
        tables = [a for a in batch if a.asset_type == "table"]
        if view == "billing":
            def billing_match(asset):
                words = set(asset.asset_id.rsplit(".",1)[-1].split("_"))
                return bool(words & {"advertiser","account"}) and bool(words & {"income","revenue","cost","spend"})
            tables.sort(key=lambda a: not billing_match(a))
        for rank, asset in enumerate(tables, 1):
            current = assets.setdefault(asset.asset_id,asset.model_copy(deep=True))
            current.meta.extra.setdefault("first_round_views",{})[view] = rank
    return list(assets.values())


DEFAULT_ASSET_TYPE = {"assets": "dataset", "lineage": "table", "caliber": "knowledge", "dimension": "table"}


def make_need(hub: CollabHub, kind: str, subject: str) -> Need:
    return Need(kind=kind, subject=subject, goal=subject, domains=hub.env.domains, asset_type=DEFAULT_ASSET_TYPE[kind])  # type: ignore[arg-type]


def _conf(cands: list[CandidateAsset]) -> float:
    """Compute confidence from the top three retrieval scores. Empty results have zero confidence."""
    top = sorted((c.retrieval_score for c in cands), reverse=True)[:3]
    return round(mean(top), 4) if top else 0.0


def _topk(hub: CollabHub, limit: int | None = None) -> int:
    """Use the role's planned retrieval limit or the default top-k."""
    return limit if limit and limit > 0 else hub.deps.settings.PREINJECT_RETRIEVAL_TOPK


async def _carrier_card(hub: CollabHub, role: str, metric: str, who: str):
    """Reuse existing BI evidence, retrieve it locally if possible, or ask a capable role."""
    agent = hub.agents.get(role)
    produce = (lambda: fetch_assets(hub, role, metric)) if agent is not None and "assets" in agent.spec.serves else None
    return await hub.obtain(make_need(hub, "assets", metric), requester=role, who=who, produce=produce)


def _query(hub: CollabHub, kind: str, subject: str, rewrite: str | None = None) -> str:
    if kind in ("assets","lineage") and hub.env.recall_params.get("schema_lookup"):
        return hub.env.recall_params["schema_lookup"]
    target = rewrite or subject
    if hub.first_round_variant in ("B", "C"):
        return role_query(hub.env.contract, kind, target)
    return target


async def fetch_assets(hub: CollabHub, role: str, metric: str, hints: list[str] | None = None, query: str | None = None, limit: int | None = None) -> EvidenceCard:
    """Resolve BI candidates together with known asset identifiers from other roles."""
    env = hub.env
    found = {c.asset_id: c for c in await env.deps.bi.search(_query(hub, "assets", metric, query), limit=_topk(hub, limit), cookie=env.cookie, params=env.recall_params)}
    thin = lambda c: not c.meta.grain or not c.meta.partition_latest                  # Resolve assets with missing metadata.
    hinted = [h for h in (hints or []) if h not in found or thin(found[h])]
    for c in await hub.read_metadata(hinted) if hinted else []:
        if c.asset_id not in found or not thin(c):                                    # Replace only when the resolved metadata is more complete.
            found[c.asset_id] = c
    found = list(found.values())
    cands = from_bi(found)
    evs = [Evidence(id=new_evidence_id(), asset_id=c.asset_id, kind=EvidenceKind.GRAIN, statement=f"{c.name}: grain={c.meta.grain or 'unknown'}",
                    value=c.meta.grain, role=hub.role_of(role), source="bi_asset", confidence=0.7) for c in cands]
    card = EvidenceCard(id=new_card_id(), key=f"assets:{metric}", kind="assets", subject=metric, author=role, asset_ids=[c.asset_id for c in cands],
                        evidence_ids=[e.id for e in evs], confidence=_conf(cands), domains=env.domains, channels=[CH_BI], seeds=list(hints or []),
                        summary=f"BI retrieval found {len(cands)} assets for {metric}." + (f": {', '.join(c.asset_id for c in cands[:3])}" if cands else "")
                        + (f" Includes {len(hinted)} assets referred by other agents." if hinted else ""))
    return await hub.board.publish(card, assets=cands, evidences=evs)


def lineage_seeds(hub: CollabHub, metric: str, bi_card: EvidenceCard | None, limit: int = 5, role: str | None = None) -> list[str]:
    """Seed lineage retrieval from confirmed assets, selected knowledge and BI results."""
    env = hub.env
    seeds: list[str] = []
    for k in (hub.knowledge_for(role) if role else env.knowledge):
        if k.kind != KnowledgeKind.DIMENSION and names_goal(k, metric):
            seeds += [a for a in k.asset_ids if a not in seeds]
    if len(env.contract.metrics.value or []) <= 1:
        seeds += [a for a in env.known_assets if a not in seeds]
    if bi_card is not None and not bi_card.empty:
        seeds += [a for a in bi_card.asset_ids if a not in seeds]
    return seeds[:limit]


async def fetch_lineage(hub: CollabHub, role: str, metric: str, who: str, hints: list[str] | None = None, query: str | None = None, limit: int | None = None) -> EvidenceCard:
    """Expand known assets into related tables, datasets and charts through lineage."""
    env = hub.env
    bi = await _carrier_card(hub, role, metric, who)          # Reuse BI evidence before querying a capable agent or falling back to knowledge seeds.
    seeds = list(dict.fromkeys([*(hints or []), *lineage_seeds(hub, metric, bi.card, role=role)]))[:5]          # Prioritize asset references supplied by the referring role.
    names = [n for a in seeds if (n := (hub.board.pool.get(a).name if hub.board.pool.get(a) is not None else a))]
    params = {**env.recall_params, "seed_assets": seeds, "seed_names": list(dict.fromkeys(names))}
    if params.get("ad_account_discovery"):
        import asyncio
        if hub.account_lineage_task is None:
            hub.account_lineage_task = asyncio.create_task(account_lineage(env))
        cands = from_graph(await hub.account_lineage_task)
    else:
        cands = from_graph(await env.deps.lineage.search(_query(hub, "lineage", metric, query), limit=_topk(hub, limit), cookie=env.cookie, params=params))
    for c in cands:
        c.meta.extra["lineage_seeds"] = list(seeds)
    evs = [Evidence(id=new_evidence_id(), asset_id=c.asset_id, kind=EvidenceKind.USAGE, statement=f"Lineage retrieval found {c.name}.", role=hub.role_of(role),
                    source="graph", confidence=0.6) for c in cands]
    card = EvidenceCard(id=new_card_id(), key=f"lineage:{metric}", kind="lineage", subject=metric, author=role, asset_ids=[c.asset_id for c in cands],
                        evidence_ids=[e.id for e in evs], confidence=_conf(cands), domains=env.domains, channels=[CH_KGRAPH], seeds=list(seeds),
                        summary=f"Lineage retrieval found {len(cands)} related assets for {metric}." + (f" Seeds: {seeds}." if seeds else " No seeds available; searched by metric name."))
    return await hub.board.publish(card, assets=cands, evidences=evs)


async def fetch_caliber(hub: CollabHub, role: str, need: Need | str, who: str) -> EvidenceCard:
    if isinstance(need, str):
        need = make_need(hub, "caliber", need)
    metric, hints, query, limit = need.subject, need.hint_assets, need.query, need.limit
    goal = need.goal or metric
    env = hub.env
    items = list(await env.deps.caliber_kb.search(_query(hub, "caliber", metric, query), limit=_topk(hub, limit), cookie=env.cookie, params=env.recall_params))
    items += [k for k in hub.knowledge_for(role) if k.id not in {i.id for i in items}]    # Reuse the role's knowledge view before repeating retrieval.
    available = items
    candidate_fields = {f.casefold() for aid in hints if (a := hub.board.pool.get(aid)) for f in a.meta.fields}
    items = scope_items(available, goal, metric, hints, candidate_fields, env.contract.metrics.value or [])
    linked = [i for i in items if i.asset_ids and i.kind in (KnowledgeKind.METRIC_DEF, KnowledgeKind.ASSET_META, KnowledgeKind.DIMENSION)]
    ids = list(dict.fromkeys(a for i in linked for a in i.asset_ids))
    resolved = {c.asset_id: c for c in await hub.read_metadata(ids)} if ids else {}           # Resolve metadata for assets named by the knowledge service.
    cands, ents = from_knowledge(linked, resolved)
    evs = [Evidence(id=new_evidence_id(), asset_id=aid, kind=EvidenceKind.CALIBER, statement=it.content, value=it.content, role=hub.role_of(role),
                    source="knowledge_hybrid", confidence=max(0.3, it.relevance))
           for it in items if it.kind == KnowledgeKind.METRIC_DEF for aid in it.asset_ids]
    asset_ids = [c.asset_id for c in cands]
    if not evs and not hints:                                                                              # Ask for assets carrying the metric when no definition evidence is available.
        carriers = await _carrier_card(hub, role, metric, who)
        if carriers.card is not None:
            asset_ids += [a for a in carriers.card.asset_ids if a not in asset_ids]
    conf = round(max((e.confidence for e in evs), default=0.3 if asset_ids else 0.0), 4)
    card = EvidenceCard(id=new_card_id(), key=need.key, kind="caliber", subject=metric, author=role, asset_ids=asset_ids,
                        evidence_ids=[e.id for e in evs], entities=ents, confidence=conf, domains=env.domains, channels=[CH_KVEC], seeds=list(hints or []),
                        summary=f"Definition lookup found {len(evs)} evidence items for {metric}, linking {len(asset_ids)} assets and {len(ents)} entities.")
    # A component probe is justified only when the metric cannot already be read or
    # derived from a compatible candidate. Keep the definition that justifies it.
    if not hints:
        dims = {str(d).casefold() for d in env.contract.dimensions.value or []}
        grain = env.contract.grain.value
        carrier = hub.board.cards.get(f"assets:{metric}")
        candidates = [*cands, *(hub.board.assets_of(carrier) if carrier else [])]
        fields = [{f.casefold() for f in a.meta.fields} for a in candidates
                  if (not grain or a.meta.grain == grain) and dims <= {f.casefold() for f in a.meta.fields}]
        for item in items:
            inputs = formula_inputs(item)
            if not inputs or any(metric.casefold() in fs or {t.casefold() for t in inputs} <= fs for fs in fields):
                continue
            for part in inputs:
                if part.casefold() == metric.casefold() or any(part.casefold() in fs for fs in fields):
                    continue
                card.missing_inputs[part] = item.id
                related = [i for i in available if i.kind == KnowledgeKind.METRIC_DEF and names_goal(i, part)]
                _, entities = from_knowledge(related, {})
                card.entities.extend(e for e in entities if e not in card.entities)
    return await hub.board.publish(card, assets=cands, evidences=evs)


async def fetch_dimension(hub: CollabHub, role: str, term: str) -> EvidenceCard:
    env = hub.env
    items = [i for i in await env.deps.kh.search(_query(hub, "dimension", term), limit=3) if i.kind == KnowledgeKind.DIMENSION]
    evs = [Evidence(id=new_evidence_id(), asset_id=aid, kind=EvidenceKind.FIELD, statement=f"Dimension value {term!r} resolves to field {it.title}.", value=it.title,
                    role=hub.role_of(role), source="dim_value", confidence=max(0.3, it.relevance)) for it in items for aid in it.asset_ids]
    cands, ents = from_knowledge(items, {})
    card = EvidenceCard(id=new_card_id(), key=f"dimension:{term}", kind="dimension", subject=term, author=role, asset_ids=[c.asset_id for c in cands],
                        evidence_ids=[e.id for e in evs], entities=ents, confidence=round(max((i.relevance for i in items), default=0.0), 4),
                        domains=env.domains, channels=[CH_KVEC], summary=f"Dimension value {term!r} matched {len(items)} fields.")
    return await hub.board.publish(card, assets=cands, evidences=evs)
