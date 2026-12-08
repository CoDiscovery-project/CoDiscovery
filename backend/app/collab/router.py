"""Score role profiles to choose between a directed request and a blackboard broadcast."""
from __future__ import annotations

from ..schemas.collab import AskMode, Need, RoleProfile, RouteDecision, RoutingScore
from ..text_utils import extract_terms, overlap_coeff

W_KIND, W_ASSET, W_DOMAIN, W_TERMS, W_FOCUS = 0.40, 0.15, 0.15, 0.15, 0.15


def score_profile(need: Need, p: RoleProfile) -> RoutingScore:
    kind = 1.0 if need.kind in p.serves else 0.0
    asset = 0.5 if need.asset_type is None else (1.0 if need.asset_type in p.asset_types else 0.0)
    doms = set(need.domains)
    domain = 0.5 if not doms else (1.0 if doms <= set(p.domains) else 0.0)
    terms = overlap_coeff(set(extract_terms(need.text)), set(extract_terms(" ".join(p.keywords)))) if p.keywords else 0.0
    focus = 1.0 / len(p.serves) if p.serves else 0.0
    qf = 0.5 + 0.5 * max(0.0, min(1.0, p.quality))
    base = W_KIND * kind + W_ASSET * asset + W_DOMAIN * domain + W_TERMS * terms + W_FOCUS * focus
    parts = {"kind": kind, "asset_type": asset, "domain": domain, "terms": round(terms, 4), "focus": round(focus, 4), "quality_factor": round(qf, 4)}
    return RoutingScore(role=p.role, score=round(base * qf, 4), parts=parts)


def rank(need: Need, profiles: list[RoleProfile]) -> list[RoutingScore]:
    return sorted((score_profile(need, p) for p in profiles), key=lambda s: (-s.score, s.role))


def decide(need: Need, profiles: list[RoleProfile], *, direct_threshold: float = 0.6) -> RouteDecision:
    scores = rank(need, profiles)
    by_role = {p.role: p for p in profiles}
    top = scores[0] if scores else None

    def broadcast(reason: str) -> RouteDecision:
        return RouteDecision(mode=AskMode.BROADCAST, target=None, confidence=top.score if top else 0.0, scores=scores, reason=reason)

    if top is None or top.parts["kind"] == 0:
        return broadcast("uncovered: no role profile serves this request type")
    if len(set(need.domains)) > 1:
        return broadcast(f"cross_domain: request spans {sorted(set(need.domains))}")
    if need.domains and not set(need.domains) <= set(by_role[top.role].domains):
        return broadcast(f"domain_uncovered: {top.role} does not cover {need.domains}")
    if top.score < direct_threshold:
        return broadcast(f"low_confidence: best match {top.score:.2f} below threshold {direct_threshold:g}")
    return RouteDecision(mode=AskMode.DIRECTED, target=top.role, confidence=top.score, scores=scores,
                         reason=f"Matched {top.role} with score {top.score:.2f} at threshold {direct_threshold:g}.")
