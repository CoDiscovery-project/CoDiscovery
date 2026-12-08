"""FastAPI application serving the walkthrough and discovery endpoints."""
from __future__ import annotations

import json
import logging
from collections import OrderedDict
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import __service_name__, __version__
from .demo import DEMO_BLOCKED_PREFIXES, DEMO_CASE_ANSWERS, RATE_LIMITED_PREFIXES, RateLimiter, client_ip
from .demo_replay import question_key, recording_for, run_stage
from .services.demo_sample import is_sample_run, selected_sample_views
from .deps import Deps, build_default_deps
from .pipeline import stream_pipeline
from .roles import list_role_specs
from .settings import Settings, settings
from .stages import RunContext
from .stages.s1_preinjection import PreInjectionStage
from .roles import REGISTRY as ROLE_REGISTRY
from .requirement_tree import build_requirements, validate_owners
from .schemas.workflow import EdgeKind, WorkflowEdge, WorkflowGraph, WorkflowNode
from .stages.s2_coordination import CoordinationStage
from .stages.s3_planning import PlanningStage, evaluate_custom, evaluate_team, team_options
from .stages.s4_recall import RecallStage
from .stages.s5_selection import SelectionStage
from .structured_log import set_run, set_session, setup_logging

setup_logging(level=settings.LOG_LEVEL)
logger = logging.getLogger(__name__)


class DiscoverRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    session_id: str = "default"
    token_budget: int | None = Field(default=None, ge=0)
    # Explicit clarifications take precedence over inferred values.
    clarifications: dict[str, Any] = Field(default_factory=dict)
    max_parallel: int | None = Field(default=None, ge=1, le=16)    # Requested maximum agent concurrency.
    confirmed_assets: dict[str, list[str]] = Field(default_factory=dict)   # Previously confirmed asset IDs by metric.
    run_id: str | None = None        # Resume a matching run from its cached results.
    graph: dict[str, Any] | None = None   # Use the graph confirmed by the user for retrieval.


class TeamPlanRequest(DiscoverRequest):
    max_agents: int | None = Field(default=None, ge=1, le=16)


class EvaluateRequest(BaseModel):
    run_id: str
    graph: dict[str, Any]            # {"nodes":[{id,role,targets}], "edges":[{src,dst,kind}]}
    max_parallel: int | None = Field(default=None, ge=1, le=16)


RUN_CACHE_SIZE = 64


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def create_app(deps: Deps | None = None) -> FastAPI:
    deps = deps or build_default_deps()
    deps.profiles.ensure(list_role_specs())          # Seed profiles for every registered role and update them from run outcomes.
    ds = deps.settings
    demo = ds.DEMO_MODE
    app = FastAPI(title=__service_name__, version=__version__, **({"docs_url": None, "redoc_url": None, "openapi_url": None} if demo else {}))
    origins = [o.strip() for o in ds.CORS_ORIGINS.split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])
    if demo:        # Limit expensive requests per client.
        limiter = RateLimiter(ds.DEMO_RATE_LIMIT_PER_MIN, ds.DEMO_RATE_BURST)

        @app.middleware("http")
        async def demo_guard(request: Request, call_next):
            path = request.url.path
            if path.startswith(DEMO_BLOCKED_PREFIXES):
                return JSONResponse({"detail": "Not Found"}, status_code=404)
            if request.method != "OPTIONS" and path.startswith(RATE_LIMITED_PREFIXES):
                ok, retry = limiter.allow(client_ip(request.headers, request.client.host if request.client else None, ds.DEMO_TRUST_PROXY))
                if not ok:
                    return JSONResponse({"detail": "Rate limit exceeded — please slow down and retry shortly."}, status_code=429, headers={"Retry-After": str(retry)})
            return await call_next(request)

    async def _ctx(req: DiscoverRequest, request: Request) -> RunContext:
        return RunContext(query=req.query, deps=deps, session_id=req.session_id, clarifications=req.clarifications,
                          max_parallel=req.max_parallel, confirmed_assets=req.confirmed_assets, token_budget=req.token_budget)

    runs: OrderedDict[str, RunContext] = OrderedDict()      # In-process LRU cache for resuming runs and evaluating edited graphs.

    def _remember(ctx: RunContext) -> None:
        runs[ctx.run_id] = ctx
        runs.move_to_end(ctx.run_id)
        while len(runs) > RUN_CACHE_SIZE:
            runs.popitem(last=False)

    async def _resume(req: DiscoverRequest, request: Request) -> RunContext:
        """Resume a matching run. Reuse its contract only if the clarification is unchanged."""
        ctx = await _ctx(req, request)
        prev = runs.get(req.run_id) if req.run_id else None
        if (prev is not None and prev.query == req.query and prev.preinjection is not None
                and req.token_budget in (None, prev.preinjection.token_budget)):
            ctx.token_budget = prev.preinjection.token_budget
            ctx.run_id, ctx.preinjection = prev.run_id, prev.preinjection
            if prev.contract is not None and prev.clarifications == req.clarifications:
                ctx.contract = prev.contract
        return ctx

    @app.get("/api/health")
    async def health():
        return {"status": "ok", "service": __service_name__, "version": __version__, "demo": demo}

    @app.post("/api/discover")
    async def discover(req: DiscoverRequest, request: Request):
        """Stream stage results followed by a completion or error event."""
        ctx = await _ctx(req, request)

        async def gen():
            async for event, data in stream_pipeline(ctx):
                yield _sse(event, data)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/discover/sync")
    async def discover_sync(req: DiscoverRequest, request: Request):
        """Collect the pipeline events and return them together."""
        events: list[dict[str, Any]] = []
        async for event, data in stream_pipeline(await _ctx(req, request)):
            events.append({"event": event, **data})
        return {"events": events}

    @app.post("/api/stage1")
    async def stage1(req: DiscoverRequest, request: Request):
        """Retrieve and select knowledge. Route statuses report any partial failures."""
        ctx = await _ctx(req, request)
        set_session(ctx.session_id)
        set_run(ctx.run_id)
        ctx.preinjection = await run_stage(PreInjectionStage(), ctx)
        _remember(ctx)
        return {"run_id": ctx.run_id, "result": ctx.preinjection.model_dump(mode="json")}

    async def _through_stage2(req: DiscoverRequest, request: Request) -> RunContext:
        ctx = await _resume(req, request)
        set_session(ctx.session_id)
        set_run(ctx.run_id)
        if ctx.preinjection is None:
            ctx.preinjection = await run_stage(PreInjectionStage(), ctx)
        if ctx.contract is None:
            ctx.contract = await run_stage(CoordinationStage(), ctx)
        return ctx

    @app.post("/api/stage2")
    async def stage2(req: DiscoverRequest, request: Request):
        """Build the intent and task contract from the query and selected knowledge."""
        ctx = await _through_stage2(req, request)
        _remember(ctx)
        return {"run_id": ctx.run_id, "preinjection": ctx.preinjection.model_dump(mode="json"),
                "contract": ctx.contract.model_dump(mode="json")}

    @app.post("/api/stage3")
    async def stage3(req: TeamPlanRequest, request: Request):
        """Classify the request and score candidate workflows."""
        ctx = await _through_stage2(req, request)
        ctx.plan = None
        if ctx.contract.status == "ready":
            ctx.plan = await run_stage(PlanningStage(), ctx)
            if req.max_agents is not None:
                ctx.plan = team_options(ctx.plan, req.max_agents, build_requirements(ctx.contract, ctx.preinjection))
        _remember(ctx)
        return {"run_id": ctx.run_id, "status": ctx.contract.status, "preinjection": ctx.preinjection.model_dump(mode="json"),
                "contract": ctx.contract.model_dump(mode="json"),
                "plan": ctx.plan.model_dump(mode="json") if ctx.plan else None}

    def _requirement_owners(raw: dict[str, Any]) -> dict[str, str] | None:
        owners = raw.get("requirement_owners")
        if owners is not None and (not isinstance(owners, dict) or
                                   any(not isinstance(owner, str) for owner in owners.values())):
            raise HTTPException(400, "Assign exactly one team member to each requirement node.")
        return owners

    def _graph_from_request(raw: dict[str, Any]) -> WorkflowGraph:
        """Validate a submitted workflow. Unknown roles, cycles and dangling edges are invalid."""
        specs = {n: c.spec for n, c in ROLE_REGISTRY.items()}
        nodes = []
        for n in raw.get("nodes") or []:
            sp = specs.get(n.get("role"))
            if sp is None:
                raise HTTPException(400, f"Unknown role: {n.get('role')!r}")
            nodes.append(WorkflowNode(id=str(n.get("id")), role=sp.name, subtask=sp.description.split(": ")[0], phase=sp.phase,  # type: ignore[arg-type]
                                      channels=sorted(sp.channels), targets=[str(t) for t in (n.get("targets") or [])],
                                      check_combination=n.get("check_combination", False),
                                      check_metrics=n.get("check_metrics", []), check_dimensions=n.get("check_dimensions")))
        edges = [WorkflowEdge(src=str(e.get("src")), dst=str(e.get("dst")), kind=EdgeKind.THEN if e.get("kind") == "then" else EdgeKind.DEP)
                 for e in raw.get("edges") or []]
        g = WorkflowGraph(nodes=nodes, edges=edges, requirement_owners=_requirement_owners(raw))
        try:
            g.layers()
        except Exception as e:  # noqa: BLE001 - Invalid graph edges or cycles.
            raise HTTPException(400, f"Invalid workflow graph: {getattr(e, 'message', e)}") from e
        return g

    @app.post("/api/stage4")
    async def stage4(req: DiscoverRequest, request: Request):
        """Execute the confirmed workflow and return candidates, evidence and the collaboration trace."""
        graph = _graph_from_request(req.graph) if req.graph is not None else None
        ctx = await _through_stage2(req, request)
        prior = runs.get(ctx.run_id)
        tree_plan = (prior.plan if prior and prior.contract is ctx.contract and prior.plan
                     and prior.plan.requirements and prior.confirmed_assets == req.confirmed_assets else None)
        if graph is None and tree_plan:
            graph = tree_plan.chosen.graph.model_copy(deep=True)
        ctx.plan = ctx.recall = None
        if ctx.contract.status == "ready":
            ctx.plan = tree_plan.model_copy() if tree_plan else await run_stage(PlanningStage(), ctx)
            if graph is not None and (graph.requirement_owners is not None or tree_plan):
                tree = tree_plan.requirements if tree_plan else build_requirements(ctx.contract, ctx.preinjection)
                if not validate_owners(tree, graph, ROLE_REGISTRY):
                    raise HTTPException(400, "Assign one registered team member to each uncovered node and leave covered nodes unassigned.")
                if not tree_plan:
                    ctx.plan = team_options(ctx.plan, ctx.plan.max_parallel, tree)
                selected = evaluate_team(tree, graph, ctx.plan.context, "custom")
                if not selected.feasible:
                    raise HTTPException(400, selected.violations)
                ctx.plan.chosen = selected
            elif graph is not None:
                ctx.plan = ctx.plan.model_copy(update={"chosen": ctx.plan.chosen.model_copy(update={"graph": graph})})
            ctx.recall = await run_stage(RecallStage(), ctx)
        _remember(ctx)
        return {"run_id": ctx.run_id, "status": ctx.contract.status, "contract": ctx.contract.model_dump(mode="json"),
                "plan": ctx.plan.model_dump(mode="json") if ctx.plan else None,
                "recall": ctx.recall.model_dump(mode="json") if ctx.recall else None}

    @app.post("/api/stage5")
    async def stage5(req: DiscoverRequest, request: Request):
        """Choose primary assets per metric. Matching run inputs reuse the confirmed retrieval results."""
        prev = runs.get(req.run_id) if req.run_id else None
        ctx = await _through_stage2(req, request)
        reused = (prev is not None and prev.query == req.query and prev.contract is ctx.contract and prev.confirmed_assets == req.confirmed_assets
                  and prev.plan is not None and prev.recall is not None
                  and req.max_parallel in (None, prev.plan.max_parallel))
        ctx.plan, ctx.recall = (prev.plan, prev.recall) if reused else (None, None)      # type: ignore[union-attr]
        ctx.selection = None
        if ctx.contract.status == "ready":
            if not reused:
                ctx.plan = (prev.plan if prev and prev.contract is ctx.contract and prev.plan and prev.plan.requirements
                            else await run_stage(PlanningStage(), ctx))
                ctx.recall = await run_stage(RecallStage(), ctx)
            ctx.selection = await run_stage(SelectionStage(), ctx)
        _remember(ctx)
        recording = recording_for(ctx) if ctx.selection is not None else None
        sample = selected_sample_views(ctx.selection) if ctx.selection and is_sample_run(ctx) else None
        return {"run_id": ctx.run_id, "status": ctx.contract.status, "recall_reused": reused, "contract": ctx.contract.model_dump(mode="json"),
                **({"demo_recording": {"source_run": recording["source_run"], "optimized_review": recording["optimized_review"]}} if recording else {}),
                **({"sample_views": sample} if sample else {}),
                "demo_answer": DEMO_CASE_ANSWERS.get(question_key(req.query)) if demo and not req.clarifications and not req.confirmed_assets else None,
                "recall": ctx.recall.model_dump(mode="json") if ctx.recall else None,
                "selection": ctx.selection.model_dump(mode="json") if ctx.selection else None}

    @app.get("/api/profiles")
    async def profiles():
        """Return role capabilities and historical response statistics."""
        return [p.model_dump(mode="json") for p in deps.profiles.all()]

    @app.post("/api/plan/evaluate")
    async def plan_evaluate(req: EvaluateRequest):
        """Score a submitted workflow under the same constraints used by the planner."""
        prev = runs.get(req.run_id)
        if prev is None or prev.plan is None:
            raise HTTPException(404, "Run unavailable or planning incomplete. Call /api/stage3 first.")
        pc = prev.plan.context
        if req.max_parallel:
            pc = pc.model_copy(update={"max_parallel": req.max_parallel})
        specs = {n: c.spec for n, c in ROLE_REGISTRY.items()}
        nodes = []
        for n in req.graph.get("nodes") or []:
            sp = specs.get(n.get("role"))
            nodes.append(WorkflowNode(id=str(n.get("id")), role=str(n.get("role")), subtask=sp.description.split(": ")[0] if sp else "",
                                      phase=sp.phase if sp else "recall", channels=sorted(sp.channels) if sp else [],   # type: ignore[arg-type]
                                      targets=[str(t) for t in (n.get("targets") or [])],
                                      check_combination=n.get("check_combination", False),
                                      check_metrics=n.get("check_metrics", []), check_dimensions=n.get("check_dimensions")))
        edges = [WorkflowEdge(src=str(e.get("src")), dst=str(e.get("dst")), kind=EdgeKind.THEN if e.get("kind") == "then" else EdgeKind.DEP)
                 for e in req.graph.get("edges") or []]
        graph = WorkflowGraph(nodes=nodes, edges=edges, requirement_owners=_requirement_owners(req.graph))
        if prev.plan.requirements and not validate_owners(prev.plan.requirements, graph, ROLE_REGISTRY):
            raise HTTPException(400, "Assign one registered team member to each uncovered node and leave covered nodes unassigned.")
        if prev.plan.requirements:
            return evaluate_team(prev.plan.requirements, graph, pc, "custom").model_dump(mode="json")
        return evaluate_custom(pc, graph).model_dump(mode="json")

    @app.get("/api/roles")
    async def roles():
        return [{"name": s.name, "description": s.description, "phase": s.phase, "channels": sorted(s.channels),
                 "dims": sorted(s.dims), "max_concurrency": s.max_concurrency} for s in list_role_specs()]

    _mount_ui(app, ds)
    return app


def _mount_ui(app: FastAPI, s: Settings) -> None:
    page = s.UI_HTML_PATH.read_text(encoding="utf-8")

    @app.get("/", include_in_schema=False)
    async def index():
        return HTMLResponse(page)


app = create_app()
