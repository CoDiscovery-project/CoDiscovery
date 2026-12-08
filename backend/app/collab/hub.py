"""Coordinate retrieval claims, reuse and inter-agent requests."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from ..schemas.collab import (
    AgentInfo, Ask, AskMode, AskRecord, AskReply, CollabEvent, CollabTrace, EvidenceCard, Need, ReplyKind, ReuseEvent,
)
from ..schemas.recall import BoardEntryKind, CandidateAsset
from ..schemas.knowledge import recall_consumer
from . import handoff as handoff_mod
from . import router
from .blackboard import Blackboard
from .llm import RecallLLM
from .registry import ProfileRegistry

if TYPE_CHECKING:  # pragma: no cover
    from ..deps import Deps
    from ..roles.base import Role
    from ..schemas.knowledge import KnowledgeItem
    from ..schemas.task import TaskContract

logger = logging.getLogger(__name__)
REUSE_ADOPT_WEIGHT = 0.5      # Weight implicit adoption through reuse below a direct response.


@dataclass
class RoleEnv:
    """Shared retrieval services, task contract, injected knowledge and parameters."""

    deps: "Deps"
    contract: "TaskContract"
    knowledge: list["KnowledgeItem"] = field(default_factory=list)    # Global fallback knowledge for roles without a dedicated view.
    views: dict[str, list["KnowledgeItem"]] = field(default_factory=dict)   # Consumer-specific subsets of the global selection.
    cookie: str | None = None
    recall_params: dict[str, Any] = field(default_factory=dict)
    known_assets: list[str] = field(default_factory=list)     # Known sources can seed lineage expansion.

    @property
    def domains(self) -> list[str]:
        d = self.contract.intent.domain if self.contract.intent else None
        return [d] if d else []

    def knowledge_of(self, consumer: str) -> list["KnowledgeItem"]:
        """Return the consumer's knowledge view; preserve an explicitly empty view."""
        v = self.views.get(consumer)
        return self.knowledge if v is None else v


@dataclass
class Resolution:
    card: EvidenceCard | None
    how: str                                # reuse | reuse_wait | own | ask | none
    record: AskRecord | None = None


class CollabHub:
    def __init__(self, board: Blackboard, registry: ProfileRegistry, agents: dict[str, "Role"], env: RoleEnv):
        self.board, self.registry, self.agents, self.env = board, registry, agents, env
        self.settings = env.deps.settings
        self._metadata: dict[str, CandidateAsset] = {}
        self._metadata_reads: dict[str, asyncio.Task] = {}
        self.account_lineage_task = None
        self.first_round_variant = env.recall_params.get("first_round_variant")
        self.catalog_candidates: list[CandidateAsset] = []
        self.catalog_owner: str | None = None
        self.catalog_status = "skipped"
        self.trace = CollabTrace()
        self._ask_seq = 0
        self._handed: set[str] = set()                                   # Deduplicate handoffs by need key.
        self._handoff_budget = self.settings.COLLAB_HANDOFF_MAX_TOTAL
        self.llm = RecallLLM(env.deps.llm, self.settings)               # Model limits and statistics are shared across the run.
        self.limits: dict[str, int] = {}                                 # Current result limit by need key.
        self.needs: dict[str, Need] = {}                                 # Remember the rewritten request for supplemental retrieval.
        self.judged: dict[str, set[str]] = {}                            # Review only assets that have not been assessed.
        self.angles: dict[str, list[str]] = {}                           # Alternative search queries by need key.
        self.info: dict[str, AgentInfo] = {
            a: AgentInfo(agent_id=a, role=r.spec.name, replica=r.replica, replicas=r.replicas, targets=list(r.targets)) for a, r in agents.items()
        }

    async def _load_metadata(self, ids):
        try:
            assets = await self.deps.bi.get(ids)
            self._metadata.update({asset.asset_id: asset for asset in assets})
        finally:
            for aid in ids:
                self._metadata_reads.pop(aid, None)

    async def read_metadata(self, ids):
        # Register the whole batch before yielding. Disjoint batches can run concurrently.
        pending = {self._metadata_reads[i] for i in ids if i in self._metadata_reads}
        missing = [i for i in dict.fromkeys(ids) if i not in self._metadata and i not in self._metadata_reads]
        if missing:
            task = asyncio.create_task(self._load_metadata(missing))
            self._metadata_reads.update(dict.fromkeys(missing, task))
            pending.add(task)
        if pending:
            await asyncio.gather(*(asyncio.shield(task) for task in pending))
        return [self._metadata[aid].model_copy(deep=True) for aid in ids if aid in self._metadata]

    def _emit(self, kind: str, a: str, b: str | None = None, *, need: Need | str = "", note: str = "", sub: str = "") -> None:
        key = need.key if isinstance(need, Need) else need
        via, hop = (need.via, need.hop) if isinstance(need, Need) else ("", 0)
        self.trace.events.append(CollabEvent(seq=len(self.trace.events) + 1, kind=kind, a=a, b=b, need_key=key, note=note, sub=sub, via=via, hop=hop,
            goal=(need.goal or need.subject) if isinstance(need, Need) else "", gap=need.gap if isinstance(need, Need) else ""))  # type: ignore[arg-type]

    @property
    def roles(self) -> dict[str, "Role"]:      # The key is the agent instance ID.
        return self.agents

    def role_of(self, agent_id: str) -> str:
        r = self.agents.get(agent_id)
        return r.spec.name if r is not None else agent_id

    def knowledge_for(self, agent_or_role: str) -> list["KnowledgeItem"]:
        """Return the knowledge view for an agent or role."""
        return self.env.knowledge_of(recall_consumer(self.role_of(agent_or_role)))

    @property
    def deps(self) -> "Deps":
        return self.env.deps

    def _record(self, agent_id: str, outcome: str, weight: float = 1.0) -> None:
        """Record agent outcomes against the shared role profile."""
        role = self.role_of(agent_id)
        if self.registry.get(role) is not None:
            self.trace.profile_updates.append(self.registry.record(role, outcome, weight=weight))

    async def obtain(self, need: Need, requester: str, who: str,
                     produce: Callable[[], Awaitable[EvidenceCard | None]] | None = None) -> Resolution:
        """Obtain evidence using a unique claim token for each requester."""
        card = self.board.lookup(need, require_content=produce is None)
        if card is not None:
            return self._reuse(card, requester, waited=False)
        owner = self.board.claimed_by(need.key)
        if owner is not None and owner != who:
            self._emit("subscribe", requester, owner if owner in self.agents else None, need=need, note="waiting for an ongoing check")
            card = await self.board.wait_card(need.key, self.settings.COLLAB_WAIT_SEC)
            if card is not None and (produce is not None or not card.empty):
                return self._reuse(card, requester, waited=True)
        if produce is not None:
            return await self._produce(need, requester, who, produce)
        return await self._ask(need, requester, who)

    def _reuse(self, card: EvidenceCard, requester: str, *, waited: bool) -> Resolution:
        self.board.mark_reused(card)
        self.trace.reuse.append(ReuseEvent(need_key=card.key, card_id=card.id, author=card.author, by=requester, waited=waited))
        if card.author != requester:                       # Reuse within the same agent does not count as collaboration.
            self._emit("reuse", card.author, requester, need=card.key, note=f"reuse {card.key}", sub="waited" if waited else "")
        if requester in self.info and card.key not in self.info[requester].reused:
            self.info[requester].reused.append(card.key)
        if card.author != requester:
            self._record(card.author, "adopted", REUSE_ADOPT_WEIGHT)
        return Resolution(card, "reuse_wait" if waited else "reuse")

    async def _produce(self, need: Need, requester: str, who: str, produce: Callable[[], Awaitable[EvidenceCard | None]]) -> Resolution:
        claimed = await self.board.try_claim(who, need.key)        # After the shared claim times out, continue with an independent probe.
        try:
            card = await produce()
        except BaseException:
            if claimed:
                self.board.release(need.key)
            raise
        if card is None and claimed:
            self.board.release(need.key)
        self.trace.retrievals.append(need.key)
        if requester in self.info and need.key not in self.info[requester].produced:
            self.info[requester].produced.append(need.key)
        self._emit("probe", requester, need=need, note=f"probe {need.key}")
        if card is not None and not card.empty:
            await self._handoff(card, need, requester)                 # Route discovered leads to a capable agent.
        else:
            await self.retry_other_angle(need, requester)              # Retry empty results with alternate phrasing under the handoff budget.
        return Resolution(card, "own")

    async def supplement(self, key: str, requester: str, limit: int, query: str | None,
                         produce: Callable[[Need], Awaitable[EvidenceCard | None]]) -> EvidenceCard | None:
        """Repeat a retrieval with a larger limit and retain the previous card if no evidence is added."""
        base = self.needs.get(key)
        old = self.board.cards.get(key)
        if base is None or old is None:
            return None
        need = base.model_copy(update={"limit": limit, **({"query": query} if query else {})})
        try:
            card = await produce(need)
        except Exception as e:  # noqa: BLE001 - Keep existing results if supplemental retrieval fails.
            logger.info("supplement %s failed: %s", key, e)
            return None
        if card is None or len(set(card.asset_ids) - set(old.asset_ids)) == 0:
            return None
        self.limits[key] = limit
        self.needs[key] = need
        self.trace.supplements.append(key)
        self._emit("probe", requester, need=need, note=f"supplement {key} limit={limit}", sub="supplement")
        return card

    async def retry_other_angle(self, need: Need, requester: str) -> int:
        """Submit alternate phrasings as new needs within the existing handoff budget."""
        alts = [a for a in self.angles.get(need.key, []) if a and a.casefold() != need.subject.casefold()]
        if not alts or need.hop >= self.settings.COLLAB_HANDOFF_MAX_DEPTH:
            return 0
        fan = self.settings.COLLAB_HANDOFF_FANOUT
        return await self.delegate(requester, [
            need.model_copy(update={"subject": a, "query": a, "question": "", "via": need.key, "hop": need.hop + 1, "hint_assets": []}) for a in alts[:fan]
        ])

    async def _handoff(self, card: EvidenceCard, need: Need, author: str) -> None:
        """Route discoveries to other roles within the configured depth limit."""
        if need.hop >= self.settings.COLLAB_HANDOFF_MAX_DEPTH:
            return
        await self.delegate(author, handoff_mod.follow_ups(self, card, need))

    async def delegate(self, author: str, needs: list[Need]) -> int:
        """Resolve follow-up needs locally when possible; route remaining needs to capable agents."""
        if self.first_round_variant or not self.settings.COLLAB_HANDOFF_ENABLED:
            return 0
        jobs = []
        for n in needs:
            if self._handoff_budget <= 0:
                break
            if n.key in self._handed or n.key in self.board.cards:
                continue
            me = self.agents.get(author)
            owners = self.owners(n)
            me_can = me is not None and n.kind in me.spec.serves and (not owners or author in owners)
            # Resolve a lead locally if the role can handle it; share evidence through claims.
            others = [] if me_can else [a for a, r in self.agents.items() if a != author and n.kind in r.spec.serves]
            if not others and not me_can:
                continue
            self._handed.add(n.key)
            self._handoff_budget -= 1
            if author in self.info and others:
                self.info[author].handoffs += 1
            jobs.append(self._do_handoff(n, author, bool(others)))
        if jobs:
            for r in await asyncio.gather(*jobs, return_exceptions=True):
                if isinstance(r, BaseException):
                    logger.warning("handoff failed: %s", r)
        return len(jobs)

    def deliver(self, src: str, dst: str, n: int) -> None:
        """Deliver predecessor results along workflow dependency edges."""
        self._emit("deliver", src, dst, note=f"{n} candidates")

    def report_check(self, agent: str, checked: int, issues: int, note: str) -> None:
        if agent in self.info:
            self.info[agent].checked += checked
            self.info[agent].issues += issues
        self._emit("check", agent, note=note)

    async def _do_handoff(self, n: Need, author: str, to_others: bool) -> None:
        who = f"{author}#handoff:{n.key}"
        if to_others:
            await self._ask(n, author, who)
        else:
            await self.obtain(n, requester=author, who=who, produce=lambda: self.agents[author].produce(n, self, who))

    def owners(self, need):
        goal = (need.goal or need.subject).casefold()
        return [a for a, r in self.agents.items() if need.kind in r.spec.serves
                and goal in {t.casefold() for t in r.targets}]

    def _holds(self, agent_id: str, need: Need) -> bool:
        """Check whether the agent owns the claim, published the card or targets its subject."""
        card = self.board.cards.get(need.key)
        return self.board.claimed_by(need.key) == agent_id or (card is not None and card.author == agent_id) or need.subject in self.agents[agent_id].targets

    def _priority(self, agent_id: str, need: Need) -> tuple:
        """Prefer an instance that already owns the need, then the least busy instance and stable ID."""
        return (0 if self._holds(agent_id, need) else 1, self.agents[agent_id]._active, agent_id)

    def _pick_agent(self, role: str, need: Need, exclude: set[str]) -> str | None:
        cands = [a for a, r in self.agents.items() if r.spec.name == role and a not in exclude]
        return min(cands, key=lambda a: self._priority(a, need)) if cands else None

    async def _ask(self, need: Need, requester: str, who: str) -> Resolution:
        self._ask_seq += 1
        me_role = self.role_of(requester)
        present = [a for a in self.agents if a != requester and self.registry.get(self.role_of(a)) is not None]
        owners = self.owners(need) if need.via else []
        if owners:
            present = [a for a in present if a in owners]
        roles = list(dict.fromkeys(self.role_of(a) for a in present))          # Instances of a role share one capability profile.
        decision = router.decide(need, [self.registry.get(r) for r in roles], direct_threshold=self.settings.COLLAB_DIRECT_THRESHOLD)
        target = self._pick_agent(decision.target, need, set(self.agents) - set(present)) if decision.mode == AskMode.DIRECTED and decision.target else None
        directed = target is not None
        if decision.mode == AskMode.DIRECTED and not directed:
            decision = decision.model_copy(update={"mode": AskMode.BROADCAST, "target": None, "reason": "uncovered: no available instance of the target role"})
        if present and not need.question and not need.via:                      # Write a standalone question after routing unless the handoff already provides its context.
            from ..roles.llm_agent import compose_question                      # Import locally to avoid a circular dependency.
            q = await compose_question(self, me_role, need)
            if q:
                need = need.model_copy(update={"question": q})
        ask = Ask(id=f"ask{self._ask_seq}", from_role=requester, to_role=target, mode=AskMode.DIRECTED if directed else AskMode.BROADCAST,
                  question=need.text, need=need)
        rec = AskRecord(ask_id=ask.id, requester=requester, requester_role=me_role, target_agent=target, need_key=need.key, route=decision, ask=ask)
        self.trace.asks.append(rec)
        if requester in self.info:
            self.info[requester].asks_made += 1
        if directed:
            self._emit("ask", requester, target, need=need, note=need.text, sub=decision.reason)
        served: tuple[str, AskReply] | None = None
        declined: set[str] = set()

        if directed:
            reply = await self.agents[target].respond(ask, self)                 # type: ignore[index]
            rec.replies.append(reply)
            if reply.kind == ReplyKind.ANSWER:
                served = (target, reply)                                          # type: ignore[assignment]
            else:                                                                  # If a directed request is declined, other instances may volunteer.
                declined.add(target)                                               # type: ignore[arg-type]
                self.info[target].declined += 1                                    # type: ignore[index]
                self._record(target, "declined")                                   # type: ignore[arg-type]
                self._emit("decline", target, requester, need=need, note=reply.reason)       # type: ignore[arg-type]
                rec.replies.append(AskReply(ask_id=ask.id, from_role=requester, kind=ReplyKind.DOWNGRADE,
                                            answer="The recipient declined. Broadcasting the request to the board.", reason=reply.reason))
        if served is None:
            served = await self._broadcast(ask, rec, present, declined)

        card = None
        if served is not None:
            agent, reply = served
            rec.served_by, rec.served_role, rec.card_id = agent, self.role_of(agent), reply.card_id
            via = "reply" if reply.kind == ReplyKind.ANSWER else "volunteer"
            card = self.board.get_card(reply.card_id)
            if card is not None and not card.empty and card.confidence >= self.settings.COLLAB_ADOPT_MIN_CONF:
                rec.outcome = "adopted"
                self.info[agent].asks_served += 1
                self._record(agent, "adopted")
                self._emit(via, agent, requester, need=need, note=card.summary, sub="adopted")
            else:
                rec.outcome, card = "ignored", None                                # Record an unusable response as ignored.
                if not need.via:                                                    # An empty follow-up does not penalize the responding role.
                    self._record(agent, "ignored")
                self._emit(via, agent, requester, need=need, note="No response met the confidence threshold.", sub="ignored")
        else:
            self._emit("unanswered", requester, need=need, note="No agent volunteered or responded.")
        return Resolution(card, "ask" if card is not None else "none", rec)

    async def _broadcast(self, ask: Ask, rec: AskRecord, present: list[str], declined: set[str]) -> tuple[str, AskReply] | None:
        need = ask.need
        assert need is not None
        await self.board.post(ask.from_role, BoardEntryKind.BROADCAST, f"ask:{need.key}", {"ask_id": ask.id, "question": ask.question}, 0.3)
        self._emit("broadcast", ask.from_role, need=need, note="Directed request declined. Broadcasting to the board." if declined else ask.question,
                   sub="downgraded" if declined else rec.route.reason)
        bids = list(await asyncio.gather(*(self.agents[a].bid(need, self, ask.from_role) for a in present if a not in declined)))      # Evaluate available volunteers concurrently.
        rec.bids.extend(bids)
        b_ask = ask.model_copy(update={"mode": AskMode.BROADCAST, "to_role": None})
        # Break ties by ownership, workload and stable agent ID.
        for b in sorted((b for b in bids if b.volunteered), key=lambda b: (-b.fit, *self._priority(b.role, need))):
            reply = await self.agents[b.role].respond(b_ask, self)
            if reply.kind == ReplyKind.ANSWER:
                reply = reply.model_copy(update={"kind": ReplyKind.VOLUNTEER})
                rec.replies.append(reply)
                return b.role, reply
            rec.replies.append(reply)                                               # Try the next volunteer if the current agent becomes unavailable.
            self.info[b.role].declined += 1
            self._record(b.role, "declined")
        return None

    def finalize(self) -> CollabTrace:
        self.trace.agents = list(self.info.values())
        self.trace.llm = self.llm.usage()
        self.trace.summarize()
        self.registry.flush()
        return self.trace


def build_hub(agents: dict[str, "Role"], deps: "Deps", *, contract: "TaskContract", knowledge: list["KnowledgeItem"], cookie: str | None,
              recall_params: dict[str, Any], known_assets: list[str] | None = None, board: Blackboard | None = None,
              views: dict[str, list["KnowledgeItem"]] | None = None) -> CollabHub:
    deps.profiles.ensure([r.spec for r in agents.values()])
    env = RoleEnv(deps=deps, contract=contract, knowledge=knowledge, views=dict(views or {}), cookie=cookie, recall_params=recall_params,
                  known_assets=list(known_assets or []))
    return CollabHub(board or Blackboard(), deps.profiles, agents, env)
