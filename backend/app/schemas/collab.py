"""Contracts for needs, evidence cards, role profiles, routing decisions and collaboration events."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

NeedKind = Literal["assets", "lineage", "caliber", "dimension"]
Outcome = Literal["adopted", "ignored", "declined", "unanswered"]

QUESTION_TEMPLATES: dict[str, str] = {
    "assets": "Which assets contain {s} (dashboards, datasets or charts)?",
    "lineage": "Which tables and fields are related to {s} through lineage?",
    "caliber": "What definition and usage constraints apply to {s}?",
    "dimension": "Which fields correspond to dimension value {s}?",
}


class Need(BaseModel):
    """A reusable retrieval need, identified by its canonical key."""

    kind: NeedKind
    subject: str                                   # Metric name or dimension value.
    domains: list[str] = Field(default_factory=list)   # Multiple domains denote a cross-domain request.
    asset_type: str | None = None                  # Optional preferred asset types.
    question: str = ""
    goal: str = ""
    gap: str = ""
    hint_assets: list[str] = Field(default_factory=list)   # Known assets from the discovery that triggered this request.
    via: str = ""                                          # Evidence key for a handoff; empty for the agent's own need.
    hop: int = 0                                           # Zero denotes an agent's own need.
    query: str = ""                                        # Query wording is excluded from the need key.
    limit: int = 0                                         # Result limit is excluded from the need key.

    @property
    def key(self) -> str:
        key = f"{self.kind}:{self.subject}"
        if self.kind == "caliber" and self.hint_assets and self.goal:
            import json
            return key + ":" + json.dumps([self.goal, sorted(set(self.hint_assets))], ensure_ascii=False)
        return key

    @property
    def domain(self) -> str | None:
        return self.domains[0] if self.domains else None

    @property
    def text(self) -> str:
        return self.question or QUESTION_TEMPLATES[self.kind].format(s=self.subject)


class RelatedEntity(BaseModel):
    """An entity associated with retrieved knowledge."""

    kind: Literal["metric", "dimension", "asset"]
    name: str
    asset_ids: list[str] = Field(default_factory=list)
    source: str = ""


class EvidenceCard(BaseModel):
    """Reusable evidence published for a retrieval need."""

    id: str
    key: str                                       # = Need.key
    kind: NeedKind
    subject: str
    author: str                                    # Role that published the card.
    asset_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    missing_inputs: dict[str, str] = Field(default_factory=dict)  # formula operand -> definition id
    entities: list[RelatedEntity] = Field(default_factory=list)
    seeds: list[str] = Field(default_factory=list)       # Seed assets used for lineage expansion.
    summary: str = ""
    confidence: float = 0.0
    domains: list[str] = Field(default_factory=list)
    channels: list[str] = Field(default_factory=list)
    seq: int = 0
    reuse_count: int = 0

    @property
    def empty(self) -> bool:
        return not (self.asset_ids or self.evidence_ids or self.entities)


class AskMode(str, Enum):
    DIRECTED = "directed"    # A strong profile match permits a directed request.
    BROADCAST = "broadcast"  # Broadcast when there is no suitable direct route.


class ReplyKind(str, Enum):
    ANSWER = "answer"
    DECLINE = "decline"        # A role may decline with a reason.
    DOWNGRADE = "downgrade"    # A declined directed request can be broadcast.
    VOLUNTEER = "volunteer"    # Agents may volunteer to answer a broadcast.


class Ask(BaseModel):
    id: str
    from_role: str
    to_role: str | None = None
    mode: AskMode
    question: str
    need: Need | None = None


class AskReply(BaseModel):
    ask_id: str
    from_role: str
    kind: ReplyKind
    answer: str = ""
    reason: str = ""            # Reason for declining or volunteering.
    card_id: str | None = None
    confidence: float = 0.0


class RoleStats(BaseModel):
    asks: int = 0               # Number of incoming requests.
    answered: int = 0
    adopted: int = 0            # Responses adopted, including reused evidence.
    ignored: int = 0            # Responses ignored.
    declined: int = 0           # Requests declined.


class RoleProfile(BaseModel):
    """Role capabilities and historical response quality."""

    role: str
    domains: list[str] = Field(default_factory=list)       # Supported business domains.
    serves: list[str] = Field(default_factory=list)        # Supported need types.
    asset_types: list[str] = Field(default_factory=list)   # Preferred asset types.
    keywords: list[str] = Field(default_factory=list)      # Profile search terms.
    channels: list[str] = Field(default_factory=list)
    quality: float = 0.7                                   # Exponentially weighted response quality in the unit interval.
    stats: RoleStats = Field(default_factory=RoleStats)
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))


class RoutingScore(BaseModel):
    role: str
    score: float
    parts: dict[str, float] = Field(default_factory=dict)  # kind / asset_type / domain / terms / focus / quality_factor


class RouteDecision(BaseModel):
    mode: AskMode
    target: str | None = None
    confidence: float = 0.0
    scores: list[RoutingScore] = Field(default_factory=list)
    reason: str = ""


class Bid(BaseModel):
    role: str
    volunteered: bool
    fit: float = 0.0
    reason: str = ""


class ReuseEvent(BaseModel):
    need_key: str
    card_id: str
    author: str
    by: str
    waited: bool = False        # True when the requester waited for an existing claim.


class AskRecord(BaseModel):
    """Record the requester, responding agent and target by workflow node identifier."""

    ask_id: str
    ask: Ask | None = None
    requester: str
    requester_role: str = ""
    target_agent: str | None = None    # Agent instance chosen after role-level routing.
    served_role: str | None = None
    need_key: str
    route: RouteDecision
    replies: list[AskReply] = Field(default_factory=list)
    bids: list[Bid] = Field(default_factory=list)
    served_by: str | None = None
    card_id: str | None = None
    outcome: Outcome = "unanswered"


class ProfileUpdate(BaseModel):
    role: str
    outcome: Literal["adopted", "ignored", "declined"]
    quality_before: float
    quality_after: float


class AgentInfo(BaseModel):
    """One independently scheduled instance of a role."""

    agent_id: str
    role: str
    replica: int = 1
    replicas: int = 1
    targets: list[str] = Field(default_factory=list)
    requirement_ids: list[str] = Field(default_factory=list)
    knowledge_ids: list[str] | None = None  # Older recordings did not capture the member's input view.
    status: str = ""
    produced: list[str] = Field(default_factory=list)     # Needs actually investigated by this agent.
    reused: list[str] = Field(default_factory=list)       # Needs resolved from another agent's evidence.
    asks_made: int = 0
    asks_served: int = 0
    declined: int = 0
    handoffs: int = 0          # Number of handoffs initiated by this agent.
    checked: int = 0           # Candidates checked by the selection role.
    issues: int = 0            # Selection issues requiring further evidence.


class CollabEvent(BaseModel):
    """Ordered collaboration event for rendering the agent timeline."""

    seq: int
    kind: Literal["probe", "reuse", "subscribe", "ask", "reply", "decline", "broadcast", "volunteer", "unanswered", "deliver", "check"]
    a: str
    b: str | None = None
    need_key: str = ""
    goal: str = ""
    gap: str = ""
    note: str = ""
    sub: str = ""
    via: str = ""      # Triggering evidence key for a discovery-driven handoff.
    hop: int = 0


class LLMUsage(BaseModel):
    """Model usage and fallback statistics for an entire retrieval run."""

    enabled: bool = False
    calls: int = 0
    failures: int = 0           # Failed or timed-out model calls.
    fallbacks: int = 0          # Fallbacks caused by a failure or exhausted budget.
    max_calls: int = 0
    budget_exhausted: bool = False
    by_purpose: dict[str, int] = Field(default_factory=dict)


class CollabTrace(BaseModel):
    reuse: list[ReuseEvent] = Field(default_factory=list)
    asks: list[AskRecord] = Field(default_factory=list)
    profile_updates: list[ProfileUpdate] = Field(default_factory=list)
    agents: list[AgentInfo] = Field(default_factory=list)   # Per-agent identity and collaboration statistics.
    events: list[CollabEvent] = Field(default_factory=list) # Events in observed execution order.
    retrievals: list[str] = Field(default_factory=list)    # Actual probes, including duplicates.
    stats: dict[str, int] = Field(default_factory=dict)
    llm: LLMUsage = Field(default_factory=LLMUsage)
    supplements: list[str] = Field(default_factory=list)    # Supplemental retrieval attempts are counted separately.

    def summarize(self) -> dict[str, int]:
        a = self.asks
        self.stats = {
            "retrievals": len(self.retrievals), "supplements": len(self.supplements), "reuse_hits": len(self.reuse), "reuse_waited": sum(1 for r in self.reuse if r.waited),
            "asks": len(a), "directed": sum(1 for x in a if x.route.mode == AskMode.DIRECTED),
            "broadcast": sum(1 for x in a if x.route.mode == AskMode.BROADCAST),
            "downgraded": sum(1 for x in a if any(r.kind == ReplyKind.DOWNGRADE for r in x.replies)),
            "declined": sum(1 for x in a for r in x.replies if r.kind == ReplyKind.DECLINE),
            "volunteered": sum(1 for x in a for r in x.replies if r.kind == ReplyKind.VOLUNTEER),
            "handoffs": sum(1 for x in a if x.ask is not None and x.ask.need is not None and x.ask.need.via),
            "adopted": sum(1 for x in a if x.outcome == "adopted"), "ignored": sum(1 for x in a if x.outcome == "ignored"),
            "unanswered": sum(1 for x in a if x.outcome == "unanswered"),
        }
        return self.stats


def new_card_id() -> str:
    import uuid
    return "card_" + uuid.uuid4().hex[:8]


__all__ = [n for n in dir() if not n.startswith("_") and n not in ("annotations", "datetime", "timezone", "Enum", "Any", "Literal", "BaseModel", "Field")]
