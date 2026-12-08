"""Replay the recorded synthetic walkthrough for its original inputs."""
import json
from functools import lru_cache
from pathlib import Path

from .schemas.knowledge import PreInjectionResult
from .schemas.recall import RecallResult
from .schemas.selection import SelectionResult
from .schemas.task import TaskContract
from .schemas.workflow import PlanningResult

QUESTION = "last 7 days dau and ctr by platform"
STAGES = {
    "stage1_preinjection": ("preinjection", PreInjectionResult),
    "stage2_coordination": ("contract", TaskContract),
    "stage3_planning": ("plan", PlanningResult),
    "stage4_recall": ("recall", RecallResult),
    "stage5_selection": ("selection", SelectionResult),
}


def question_key(query):
    return " ".join(query.casefold().split()).removesuffix(".").rstrip()


@lru_cache(maxsize=1)
def _record():
    path = Path(__file__).with_name("fixtures") / "dau_ctr_7d.json"
    return json.loads(path.read_text(encoding="utf-8"))


def recording_for(ctx):
    settings = ctx.deps.settings
    if not settings.DEMO_MODE or question_key(ctx.query) != QUESTION or ctx.clarifications or ctx.confirmed_assets:
        return None
    record = _record()
    budget = settings.PREINJECT_TOKEN_BUDGET if ctx.token_budget is None else ctx.token_budget
    if (budget != record["preinjection"]["token_budget"]
            or (ctx.max_parallel or settings.MAX_PARALLEL_AGENTS) != record["plan"]["max_parallel"]):
        return None
    if ctx.plan is not None:
        # The editor submits only id, role, targets and edges. Node captions are reconstructed.
        if ctx.plan.max_parallel != record["plan"]["max_parallel"]:
            return None
        graph = ctx.plan.chosen.graph
        if graph.requirement_owners is not None or any(node.check_combination or node.check_metrics or node.check_dimensions is not None for node in graph.nodes):
            return None
        original = record["plan"]["chosen"]["graph"]
        fields = {"id", "role", "targets"}
        if ([n.model_dump(include=fields) for n in graph.nodes] != [{k: n[k] for k in fields} for n in original["nodes"]]
                or [e.model_dump(mode="json") for e in graph.edges] != original["edges"]):
            return None
    return record


async def run_stage(stage, ctx):
    spec = STAGES.get(stage.name)
    record = recording_for(ctx) if spec else None
    if record is None:
        return await stage.run(ctx)
    key, model = spec
    result = model.model_validate(record[key])
    if isinstance(result, TaskContract):
        result.query = ctx.query
        result.intent.query = ctx.query
        result.intent.session_id = ctx.session_id
    return result
