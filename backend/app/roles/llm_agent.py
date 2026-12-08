"""Role-level model calls for query planning, candidate assessment and collaboration."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..prompts import load_prompt
from ..schemas.collab import EvidenceCard, Need
from ..schemas.recall import Evidence, EvidenceKind
from .base import RoleSpec, new_evidence_id

if TYPE_CHECKING:  # pragma: no cover
    from ..collab.hub import CollabHub

_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")
MAX_QUERY_LEN = 200
MAX_QUESTION_LEN = 300
MAX_CANDIDATES_PER_CARD = 8
MAX_ANGLES = 5


def _render(name: str, values: dict[str, str]) -> str:
    """Expand template placeholders once and preserve inserted text verbatim."""
    return _PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), load_prompt(name))


def role_text(spec: RoleSpec) -> str:
    return load_prompt(spec.template_name) if spec.template_name else f"# Role: {spec.name}\n\n{spec.description}"


def _dumps(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False, indent=2)


def contract_json(hub: "CollabHub") -> str:
    c = hub.env.contract
    it = c.intent
    return _dumps({
        "query": c.query, "domain": it.domain if it else None, "intent_type": it.intent_type if it else None,
        "slots": {n: getattr(c, n).value for n in ("metrics", "caliber", "grain", "time_range", "dimensions", "filters")},
    })


def knowledge_json(hub: "CollabHub", metrics: list[str], limit: int = 8, role: str | None = None) -> str:
    """Select the most relevant knowledge available to this role for the current metric."""
    from .metric_scope import names_goal
    items = hub.knowledge_for(role) if role else hub.env.knowledge
    rel = [k for k in items if any(names_goal(k, m) for m in metrics)] if metrics else items
    return _dumps([{"id": k.id, "kind": k.kind.value, "title": k.title, "content": k.content[:160], "asset_ids": k.asset_ids} for k in rel[:limit]]) if rel else "(none)"


@dataclass
class QueryPlan:
    query: str = ""
    angles: list[str] = field(default_factory=list)
    limit: int | None = None            # Use the bounded retrieval limit or the default top-k.


def clamp_limit(hub: "CollabHub", v: Any) -> int | None:
    """Clamp integer limits to the configured interval and reject booleans."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v:
        return None
    s = hub.settings
    return int(max(s.RECALL_MIN_LIMIT, min(s.RECALL_MAX_LIMIT, v)))


async def plan_queries(hub: "CollabHub", spec: RoleSpec, metrics: list[str], kinds: tuple[str, ...]) -> dict[str, QueryPlan]:
    """Propose a query and alternate phrasings for each metric."""
    if not hub.llm.enabled or not metrics:
        return {}
    assignments = [{"metric": m, "channels": sorted(spec.channels), "needs": list(kinds)} for m in metrics]
    prompt = _render("roles/_plan", {
        "role": role_text(spec), "assignments": _dumps(assignments), "contract": contract_json(hub), "knowledge": knowledge_json(hub, metrics, role=spec.name),
        "default_limit": str(hub.settings.PREINJECT_RETRIEVAL_TOPK), "min_limit": str(hub.settings.RECALL_MIN_LIMIT), "max_limit": str(hub.settings.RECALL_MAX_LIMIT),
    })
    data = await hub.llm.json("plan", prompt)
    raw = data.get("plans") if data else None
    out: dict[str, QueryPlan] = {}
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        m, q = item.get("metric"), item.get("query")
        if not isinstance(m, str) or m not in metrics or m in out:
            continue
        q = q.strip() if isinstance(q, str) else ""
        if len(q) > MAX_QUERY_LEN:
            q = ""
        if q and m.casefold() not in q.casefold():
            q = f"{m} {q}"                                                   # The rewritten query must retain the metric name.
        angles: list[str] = []
        for a in item.get("angles") if isinstance(item.get("angles"), list) else []:
            a = a.strip() if isinstance(a, str) else ""
            if a and len(a) <= MAX_QUERY_LEN and a.casefold() != m.casefold() and a not in angles:
                angles.append(a)
        limit = clamp_limit(hub, item.get("limit"))
        if q or angles or limit is not None:
            out[m] = QueryPlan(query=q, angles=angles[:MAX_ANGLES], limit=limit)
    return out


def _clamp01(v: Any, default: float) -> float:
    try:
        return max(0.0, min(1.0, float(v)))
    except (TypeError, ValueError):
        return default


@dataclass
class AnnotateResult:
    all_irrelevant: list[EvidenceCard] = field(default_factory=list)       # Retry with a different query when every candidate was judged irrelevant.
    more: dict[str, tuple[int, str | None]] = field(default_factory=dict)  # Store a larger result limit and an optional query for each insufficient card.


def _more_request(hub: "CollabHub", current: int, raw: Any) -> tuple[int, str | None]:
    """Increase the retrieval limit on retry without exceeding the configured maximum."""
    cap = hub.settings.RECALL_MAX_LIMIT
    asked = clamp_limit(hub, raw.get("limit")) if isinstance(raw, dict) else None
    limit = asked if asked is not None and asked > current else min(cap, current * 2)
    q = raw.get("query") if isinstance(raw, dict) else None
    q = q.strip() if isinstance(q, str) and 0 < len(q.strip()) <= MAX_QUERY_LEN else None
    return limit, q


async def annotate_results(hub: "CollabHub", agent_id: str, spec: RoleSpec, cards: list[EvidenceCard]) -> AnnotateResult:
    """Attach relevance assessments to evidence cards and request additional candidates when needed."""
    res = AnnotateResult()
    cards = [c for c in cards if c.asset_ids]
    if not hub.llm.enabled or not cards:
        return res
    payload = []
    for c in cards:
        done = hub.judged.setdefault(c.key, set())
        fresh = [a for a in hub.board.assets_of(c) if a.asset_id not in done][:MAX_CANDIDATES_PER_CARD * 4]
        if not fresh:
            continue
        payload.append({"card": c.key, "subject": c.subject, "limit": hub.limits.get(c.key) or hub.settings.PREINJECT_RETRIEVAL_TOPK,
                        "returned": len(c.asset_ids), "candidates": [
            {"asset_id": a.asset_id, "name": a.name, "type": a.asset_type, "grain": a.meta.grain, "fields": a.meta.fields[:10], "score": a.retrieval_score}
            for a in fresh]})
    if not payload:
        return res
    prompt = _render("roles/_annotate", {"role": role_text(spec), "contract": contract_json(hub), "cards": _dumps(payload),
                                         "max_limit": str(hub.settings.RECALL_MAX_LIMIT)})
    data = await hub.llm.json("annotate", prompt)
    if not data:
        return res
    by_key = {c.key: c for c in cards}
    shown = {p["card"]: {x["asset_id"] for x in p["candidates"]} for p in payload}
    verdicts: dict[str, dict[str, bool]] = {}
    evs: dict[str, list[Evidence]] = {}
    raw = data.get("judgements")
    for j in raw if isinstance(raw, list) else []:
        if not isinstance(j, dict) or not isinstance(j.get("relevant"), bool):
            continue
        key, aid = j.get("card"), j.get("asset_id")
        if key not in shown or aid not in shown[key] or aid in verdicts.get(key, {}):          # Accept only IDs present in the evidence supplied to the model.
            continue
        rel = j["relevant"]
        why = str(j.get("reason") or "").strip() or "no reason given"
        verdicts.setdefault(key, {})[aid] = rel
        evs.setdefault(key, []).append(Evidence(
            id=new_evidence_id(), asset_id=aid, kind=EvidenceKind.OTHER,
            statement=f"LLM relevance check ({by_key[key].subject}): {'relevant' if rel else 'irrelevant'} — {why}",
            value="relevant" if rel else "irrelevant", role=hub.role_of(agent_id), source="llm_filter", subject=by_key[key].subject,
            confidence=_clamp01(j.get("confidence"), 0.7 if rel else 0.2),
        ))
    for key, es in evs.items():
        await hub.board.attach_evidences(key, es)
    for key, ids in shown.items():
        hub.judged[key] |= ids                                                                  # Evaluate only newly added candidates on later passes.
    res.all_irrelevant = [by_key[k] for k, v in verdicts.items() if len(v) == len(shown[k]) and not any(v.values())]
    cov = data.get("coverage")
    for c in cov if isinstance(cov, list) else []:
        if not isinstance(c, dict) or c.get("card") not in shown or c.get("sufficient") is not False or by_key[c["card"]] in res.all_irrelevant:
            continue                                                                            # Change phrasing when no candidates are relevant.
        key = c["card"]
        cur = hub.limits.get(key) or hub.settings.PREINJECT_RETRIEVAL_TOPK
        if cur < hub.settings.RECALL_MAX_LIMIT:
            res.more[key] = _more_request(hub, cur, c.get("more"))
    return res


@dataclass
class SelfEval:
    accept: bool
    fit: float
    reason: str
    defer_to: str | None = None          # An agent declining a request may identify a better-qualified participant.


def peers_view(hub: "CollabHub", me: str, need: Need) -> list[dict[str, Any]]:
    """List agents participating in the current run for capability comparison."""
    return [{
        "agent_id": a, "role": r.spec.name, "description": r.spec.description.split(": ")[0], "serves": sorted(r.spec.serves),
        "targets": list(r.targets), "domains": sorted(r.spec.domains),
        "can_serve_this_need": need.kind in r.spec.serves and a != need.via and (not need.domains or set(need.domains) <= set(r.spec.domains)),
    } for a, r in hub.agents.items() if a != me]


def _valid_deferral(hub: "CollabHub", me: str, need: Need, requester: str, name: Any) -> str | None:
    """Check that a proposed delegate exists, can serve the request and differs from the requester."""
    if not isinstance(name, str) or not name or name == me or name == requester:
        return None
    r = hub.agents.get(name)
    if r is None or need.kind not in r.spec.serves or (need.domains and not set(need.domains) <= set(r.spec.domains)):
        return None
    return name


async def self_evaluate(hub: "CollabHub", agent_id: str, spec: RoleSpec, need: Need, *, fit_rule: float, active: int, requester: str = "") -> SelfEval | None:
    """Assess semantic fit and return None for unavailable or unsupported model decisions."""
    if not hub.llm.enabled:
        return None
    status = {"role": spec.name, "agent_id": agent_id, "Rule-based profile match": round(fit_rule, 3), "Active requests": active, "Concurrent request limit": spec.max_concurrency}
    request = {"kind": need.kind, "subject": need.subject, "question": need.text, "domains": need.domains, "hint_assets": need.hint_assets,
               "via": need.via, "hop": need.hop, "requester": requester}
    peers = peers_view(hub, agent_id, need)
    prompt = _render("roles/_selfeval", {"role": role_text(spec), "status": _dumps(status), "request": _dumps(request),
                                         "peers": _dumps({"peers": peers}), "contract": contract_json(hub)})
    data = await hub.llm.json("selfeval", prompt)
    if not data or not isinstance(data.get("accept"), bool):
        return None
    reason = str(data.get("reason") or "").strip()
    fit = _clamp01(data.get("fit"), fit_rule)
    if data["accept"]:
        return SelfEval(accept=True, fit=fit, reason=reason or "Accepted after model self-assessment")
    who = _valid_deferral(hub, agent_id, need, requester, data.get("defer_to"))
    if who is None or not reason:
        return None
    return SelfEval(accept=False, fit=fit, reason=f"{reason} (deferred to {who})", defer_to=who)


async def compose_question(hub: "CollabHub", requester_role: str, need: Need) -> str | None:
    """Draft a self-contained request that includes the subject."""
    if not hub.llm.enabled:
        return None
    via = hub.board.cards.get(need.via)
    nd = {"kind": need.kind, "subject": need.subject, "domains": need.domains, "hint_assets": need.hint_assets,
          "triggered_by": {"card": via.key, "summary": via.summary} if via is not None else None, "template_question": need.text}
    prompt = _render("roles/_ask", {"requester": requester_role, "need": _dumps(nd), "contract": contract_json(hub), "subject": need.subject})
    data = await hub.llm.json("ask", prompt)
    q = data.get("question") if data else None
    q = q.strip() if isinstance(q, str) else ""
    if not (6 <= len(q) <= MAX_QUESTION_LEN) or need.subject.casefold() not in q.casefold():
        return None
    return q
