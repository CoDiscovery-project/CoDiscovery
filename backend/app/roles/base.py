"""Role interface for parallel asset retrieval."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from ..collab.hub import CollabHub
from ..collab.blackboard import Blackboard
from ..collab.router import score_profile
from ..deps import Deps
from ..schemas.knowledge import KnowledgeItem
from ..schemas.collab import Ask, AskMode, AskReply, Bid, EvidenceCard, Need, ReplyKind
from ..schemas.recall import RoleReport
from ..schemas.task import TaskContract
from ..schemas.workflow import WorkflowNode


ALL_DOMAINS = ("transaction", "community", "commercialization", "resource_cost", "overseas")


@dataclass(frozen=True)
class RoleSpec:
    """Describe a role's retrieval channels, verification dimensions and operational limits."""

    name: str
    description: str
    phase: str = "recall"                                        # Built-in retrieval roles also supply inline selection checks.
    channels: frozenset[str] = frozenset()                       # Channels queried by this role.
    dims: frozenset[str] = frozenset()                           # Selection criteria the role can verify.
    max_concurrency: int = 3                                     # Limits simultaneous role instances and concurrent replies.
    serves: frozenset[str] = frozenset()                         # Need types the role can serve.
    asset_types: frozenset[str] = frozenset()                    # Asset types the role specializes in.
    domains: frozenset[str] = frozenset(ALL_DOMAINS)             # Supported business domains.
    keywords: tuple[str, ...] = ()                               # Terms used in profile matching.
    template: str = ""                                           # Optional role template under prompts/.

    @property
    def template_name(self) -> str | None:
        return self.template or (f"roles/{self.name}" if self.phase == "recall" else None)


@dataclass
class RoleContext:
    node: WorkflowNode
    contract: TaskContract
    knowledge: list[KnowledgeItem]
    hub: CollabHub
    upstream: dict[str, RoleReport] = field(default_factory=dict)   # All nodes can see confirmed seed assets alongside predecessor outputs.
    mode: str = "recall_and_select"                                  # Verify known assets directly in select-only mode.

    @property
    def board(self) -> Blackboard:
        return self.hub.board

    @property
    def deps(self) -> Deps:
        return self.hub.env.deps

    @property
    def cookie(self) -> str | None:
        return self.hub.env.cookie

    @property
    def recall_params(self) -> dict[str, Any]:
        return self.hub.env.recall_params


def new_evidence_id() -> str:
    return "ev_" + uuid.uuid4().hex[:8]


class Role:
    spec: RoleSpec

    def __init__(self, agent_id: str | None = None, targets: list[str] | None = None, replica: int = 1, replicas: int = 1) -> None:
        """Each workflow node owns one agent instance with its own identity and workload."""
        self.agent_id = agent_id or self.spec.name
        self.targets = list(targets or [])
        self.replica, self.replicas = replica, replicas
        self._active = 0            # Decline new requests when the active reply count reaches the role limit.

    async def run(self, rc: RoleContext) -> RoleReport:  # pragma: no cover - interface
        raise NotImplementedError

    async def produce(self, need: Need, hub: CollabHub, who: str) -> EvidenceCard | None:
        """Investigate a supported need and publish its evidence card."""
        return None

    def _fit(self, need: Need, hub: CollabHub) -> float:
        p = hub.registry.get(self.spec.name)
        return score_profile(need, p).score if p is not None else 0.0

    def _refusal(self, need: Need, hub: CollabHub, *, skip_low_fit: bool = False) -> str | None:
        """Return a reason to decline, or None when capability, domain and capacity checks pass."""
        sp = self.spec
        if need.kind not in sp.serves:
            return f"out_of_scope: {sp.name} handles {sorted(sp.serves) or 'no request types'}, excluding {need.kind}"
        if need.domains and not set(need.domains) <= set(sp.domains):
            return f"domain_uncovered: {sp.name} does not cover {sorted(set(need.domains) - set(sp.domains))}"
        if not skip_low_fit:
            low = self._low_fit(need, hub)
            if low is not None:
                return low
        if self._active >= sp.max_concurrency:
            return f"busy: concurrent request limit {sp.max_concurrency} reached"
        return None

    def _low_fit(self, need: Need, hub: CollabHub) -> str | None:
        fit = self._fit(need, hub)
        if fit < hub.settings.COLLAB_ACCEPT_MIN:
            return f"low_fit: profile score {fit:.2f} below acceptance threshold {hub.settings.COLLAB_ACCEPT_MIN:g}"
        return None

    async def _semantic_eval(self, need: Need, hub: CollabHub, requester: str = ""):
        from .llm_agent import self_evaluate           # Import locally to avoid a circular dependency on RoleSpec.
        return await self_evaluate(hub, self.agent_id, self.spec, need, fit_rule=self._fit(need, hub), active=self._active, requester=requester)

    async def bid(self, need: Need, hub: CollabHub, requester: str = "") -> Bid:
        """Evaluate a broadcast request using eligibility checks and profile or model assessment."""
        fit = self._fit(need, hub)
        if hub.llm.enabled and not need.via:               # Structured handoffs already contain their query context.
            hard = self._refusal(need, hub, skip_low_fit=True)
            if hard is not None:
                return Bid(role=self.agent_id, volunteered=False, fit=fit, reason=hard)
            if fit < hub.settings.COLLAB_ACCEPT_MIN:
                return Bid(role=self.agent_id, volunteered=False, fit=fit, reason=f"low_fit: profile score {fit:.2f} below preliminary threshold {hub.settings.COLLAB_ACCEPT_MIN:g}")
            ev = await self._semantic_eval(need, hub, requester)
            if ev is not None:
                return Bid(role=self.agent_id, volunteered=ev.accept, fit=ev.fit,
                           reason=f"llm_accept: {ev.reason}" if ev.accept else f"llm_decline: {ev.reason}")
        reason = self._refusal(need, hub)
        if reason is None and fit < hub.settings.COLLAB_VOLUNTEER_MIN:
            reason = f"low_fit: score {fit:.2f} below volunteer threshold {hub.settings.COLLAB_VOLUNTEER_MIN:g}"
        return Bid(role=self.agent_id, volunteered=reason is None, fit=fit, reason=reason or "Accepted after self-assessment")

    async def _decide(self, ask: Ask, need: Need, hub: CollabHub) -> str | None:
        """Decide whether to accept a directed request and give a reason for declining."""
        if ask.mode != AskMode.DIRECTED or not hub.llm.enabled or need.via:
            return self._refusal(need, hub)
        hard = self._refusal(need, hub, skip_low_fit=True)
        if hard is not None:
            return hard
        ev = await self._semantic_eval(need, hub, ask.from_role)
        if ev is None:
            return self._low_fit(need, hub)
        return None if ev.accept else f"llm_decline: {ev.reason}"

    async def respond(self, ask: Ask, hub: CollabHub) -> AskReply:
        """Respond to a request through evidence reuse or a new retrieval."""
        name, need = self.agent_id, ask.need
        reason = await self._decide(ask, need, hub) if need is not None else "out_of_scope: request lacks a structured need"
        if reason is not None:
            return AskReply(ask_id=ask.id, from_role=name, kind=ReplyKind.DECLINE, reason=reason)
        assert need is not None
        who = f"ask:{ask.id}"
        self._active += 1
        try:
            res = await hub.obtain(need, requester=name, who=who, produce=lambda: self.produce(need, hub, who))
        except Exception as e:  # noqa: BLE001 - Include the failure in the decline reason.
            return AskReply(ask_id=ask.id, from_role=name, kind=ReplyKind.DECLINE, reason=f"failed: retrieval raised {type(e).__name__}: {e}")
        finally:
            self._active -= 1
        if res.card is None:
            return AskReply(ask_id=ask.id, from_role=name, kind=ReplyKind.DECLINE, reason="failed: retrieval produced no evidence card")
        return AskReply(ask_id=ask.id, from_role=name, kind=ReplyKind.ANSWER, answer=res.card.summary, card_id=res.card.id, confidence=res.card.confidence)

    def _report(self, rc: RoleContext, **kw: Any) -> RoleReport:
        return RoleReport(node_id=rc.node.id, role=self.spec.name, **kw)
