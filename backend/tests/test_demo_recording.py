from fastapi.testclient import TestClient
import pytest

from app.deps import build_default_deps
from app.main import create_app
from app.settings import Settings


@pytest.fixture
def client():
    cfg = Settings(DEMO_RATE_LIMIT_PER_MIN=1000)
    return TestClient(create_app(build_default_deps(cfg)))


Q = "Last 7 days DAU and CTR by platform"


@pytest.mark.parametrize(("limit", "count"), [(4, 3), (1, 1)])
def test_classic_team_options_fit_and_assign_the_missing_dimension(client, limit, count):
    response = client.post("/api/stage3", json=dict(query=Q, max_parallel=4, max_agents=limit))
    response.raise_for_status()
    plan = response.json()["plan"]
    choices = plan["candidates"]
    assert len(choices) == count and plan["chosen"] == choices[0]
    tree = plan["requirements"]
    assert len(tree) == 7
    leaves = [n for n in tree if n["kind"] == "leaf"]
    assert [(n["axis"], n["metric"]) for n in leaves] == [
        ("platform", "DAU"), ("platform", "CTR"), ("day", "DAU"), ("day", "CTR")]
    assert all("Last 7 days" in n["label"] for n in leaves)
    rosters = set()
    allocations = set()
    for team in choices:
        graph = team["graph"]
        assert len(graph["nodes"]) <= limit
        covered = {n["id"] for n in tree if n["covered"]}
        assert covered and len(covered) < len(tree)
        assert all(n["asset_ids"] for n in tree if n["covered"])
        assert set(graph["requirement_owners"]) == {n["id"] for n in tree} - covered
        roles = {n["id"]: n["role"] for n in graph["nodes"]}
        rosters.add(tuple(sorted(roles.values())))
        allocations.add(tuple(sorted((t, roles[a]) for t, a in graph["requirement_owners"].items())))
        assert set(graph["requirement_owners"].values()) <= {n["id"] for n in graph["nodes"]}
    assert len(rosters) == len(allocations) == count
    if count == 3:
        assert any("bi_asset_discovery" in team for team in rosters)
        assert any("lineage_discovery" in team for team in rosters)
        assert all("dim_value_resolver" not in team for team in rosters)


def test_presets_react_to_the_remaining_grain_and_combination_gaps(client):
    from app.schemas.workflow import PlanningResult, RequirementNode
    from app.stages.s3_planning import team_options

    response = client.post("/api/stage3", json=dict(query=Q, max_agents=4)).json()
    base = PlanningResult.model_validate(response["plan"])
    root = RequirementNode(id="root", kind="root", label="Daily DAU", basis="grain", axis="day")
    leaf = RequirementNode(id="daily", parent="root", kind="leaf", label="Daily DAU",
                           basis="grain", axis="day", metric="DAU")
    grain_only = team_options(base, 4, [root, leaf])
    roles = {n.role for c in grain_only.candidates for n in c.graph.nodes}
    assert "bi_asset_discovery" in roles and "lineage_discovery" not in roles
    leaf.covered = True
    other = leaf.model_copy(update={"id": "ctr", "metric": "CTR"})
    combine_only = team_options(base, 4, [root, leaf, other])
    assert any(c.graph.nodes[0].role == "lineage_discovery" for c in combine_only.candidates)
    assert all(set(c.graph.requirement_owners) == {"root"} for c in combine_only.candidates)


@pytest.mark.parametrize("query", [Q, Q + "."])
def test_default_frontend_recording(client, query):
    def stage(n, **body):
        r = client.post(f"/api/stage{n}", json=dict(query=query, session_id="visitor", **body))
        r.raise_for_status()
        return r.json()

    first = stage(1, token_budget=500)
    run = first["run_id"]
    assert first["result"]["used_tokens"] == 240
    plan = stage(3, run_id=run, max_parallel=4)
    assert plan["contract"]["intent"]["session_id"] == "visitor"
    assert plan["contract"]["query"] == query and plan["plan"]["level"] == "L2"
    graph = plan["plan"]["chosen"]["graph"]
    nodes = [{k: n[k] for k in ("id", "role", "targets")} for n in graph["nodes"]]
    recall = stage(4, run_id=run, max_parallel=4, graph=dict(nodes=nodes, edges=[]))["recall"]
    result = stage(5, run_id=run, max_parallel=4)
    assert result["run_id"] == run and result["recall_reused"] and result["recall"] == recall
    assert recall["collab"]["stats"]["reuse_hits"] == 2
    ranked = sorted(recall["candidates"], key=lambda a: (-a["retrieval_score"], a["asset_id"]))
    assert len(ranked) == 11 and ranked[1]["asset_id"] == "dws.ad_ctr_m"
    assert ranked[4]["asset_id"] == "app.ad_perf_board_d"
    primary = result["selection"]["primary"]
    assert [(a["asset_id"], a["score"]["total"]) for a in primary] == [
        ("app.user_active_d", 0.95), ("app.ad_perf_board_d", 0.92)]
    assert result["demo_answer"] == {a["covers"][0]: a["asset_id"] for a in primary}
    assert result["demo_recording"]["optimized_review"]["review"]["action"] == "keep"


@pytest.mark.parametrize("params", [{"token_budget": 40}, {"max_parallel": 1},
                                    {"clarifications": {"metrics": ["CTR"]}},
                                    {"confirmed_assets": {"CTR": ["dws.ad_ctr_d"]}},
                                    {"query": "Last 30 days CTR by platform"}])
def test_modified_request_runs_normally(client, params):
    result = client.post("/api/stage5", json={"query": Q, **params})
    assert result.status_code == 200 and not result.json().get("demo_recording")


def test_alternative_graph_is_preserved_on_resume(client):
    params = dict(query=Q)
    plan = client.post("/api/stage3", json=params).json()
    graph = plan["plan"]["candidates"][1]["graph"]
    recall = client.post("/api/stage4", json=dict(params, run_id=plan["run_id"], graph=graph)).json()
    result = client.post("/api/stage5", json=dict(params, run_id=recall["run_id"])).json()
    assert result["recall"] == recall["recall"] and result["recall_reused"]
    assert not result.get("demo_recording")


def test_stage5_without_parallel_limit_respects_cached_custom_run(client):
    s4 = client.post("/api/stage4", json=dict(query=Q, max_parallel=8)).json()
    result = client.post("/api/stage5", json=dict(query=Q, run_id=s4["run_id"])).json()
    assert result["recall_reused"] and not result.get("demo_recording")


def test_dimension_assignment_changes_the_executed_checks(client):
    plan = client.post("/api/stage3", json={"query": Q}).json()
    graph = plan["plan"]["chosen"]["graph"]
    for node in graph["nodes"]:
        node["check_dimensions"] = ["platform"] if node["targets"] == ["CTR"] else []
    stage4 = client.post("/api/stage4", json=dict(query=Q, run_id=plan["run_id"], graph=graph))
    stage4.raise_for_status()
    body = stage4.json()
    notes = {e["a"]: e["note"] for e in body["recall"]["collab"]["events"] if e["kind"] == "check"}
    assert "dimensions covered" not in notes["omni_discovery@DAU"]
    assert "dimension" in notes["omni_discovery@CTR"]
    result = client.post("/api/stage5", json=dict(query=Q, run_id=body["run_id"])).json()
    assert result["recall_reused"] and not result.get("demo_recording")

def test_reassigned_requirement_checks_run_on_the_new_owner(client):
    plan = client.post("/api/stage3", json=dict(query=Q, max_parallel=4)).json()
    graph = plan["plan"]["candidates"][1]["graph"]
    assignee = next(n for n in graph["nodes"] if n["role"] == "bi_asset_discovery")
    for n in graph["nodes"]:
        n["check_dimensions"] = ["platform"] if n is assignee else []
        n["check_metrics"] = ["DAU"] if n is assignee else []
    response = client.post("/api/stage4", json=dict(query=Q, run_id=plan["run_id"], graph=graph))
    response.raise_for_status()
    events = response.json()["recall"]["collab"]["events"]
    checks = [e for e in events if e["kind"] == "check"]
    assert [e["a"] for e in checks if "metric DAU" in e["note"]] == [assignee["id"]]
    assert [e["a"] for e in checks if "dimension" in e["note"]] == [assignee["id"]]

def test_classic_tree_reassignment_is_exclusive_and_reaches_the_trace(client):
    plan = client.post("/api/stage3", json=dict(query=Q, max_agents=4)).json()
    graph = plan["plan"]["chosen"]["graph"]
    owners = graph["requirement_owners"]
    tree = plan["plan"]["requirements"]
    leaf = next(t for t in tree if t["kind"] == "leaf" and not t["covered"])
    agents = [n["id"] for n in graph["nodes"]]
    owners[leaf["id"]] = next(a for a in agents if a != owners[leaf["id"]])
    response = client.post("/api/stage4", json=dict(query=Q, run_id=plan["run_id"], graph=graph))
    response.raise_for_status()
    events = response.json()["recall"]["collab"]["events"]
    for t in tree:
        reports = [e for e in events if e["kind"] == "check" and e["note"].startswith(t["label"] + " — ")]
        assert [e["a"] for e in reports] == ([] if t["covered"] else [owners[t["id"]]])
    del owners[leaf["id"]]
    assert client.post("/api/stage4", json=dict(query=Q, run_id=plan["run_id"], graph=graph)).status_code == 400
    graph.pop("requirement_owners")
    assert client.post("/api/stage4", json=dict(query=Q, run_id=plan["run_id"], graph=graph)).status_code == 400

def test_classic_tree_uses_this_runs_metrics_grain_and_window(client):
    run = client.post("/api/stage3", json=dict(query="Last 14 days weekly GMV by channel", max_agents=3)).json()
    leaves = [t for t in run["plan"]["requirements"] if t["kind"] == "leaf"]
    assert [(t["metric"], t["axis"]) for t in leaves] == [("GMV", "channel"), ("GMV", "week")]
    assert all("Last 14 days" in t["label"] for t in leaves)

def test_covered_requirement_rejects_assignment(client):
    run = client.post("/api/stage3", json=dict(query=Q, max_agents=3)).json()
    graph = run["plan"]["chosen"]["graph"]
    covered = next(t for t in run["plan"]["requirements"] if t["covered"])
    graph["requirement_owners"][covered["id"]] = graph["nodes"][0]["id"]
    assert client.post("/api/plan/evaluate", json=dict(run_id=run["run_id"], graph=graph)).status_code == 400


def test_partial_or_complete_coverage_uses_selected_knowledge_only():
    from app.requirement_tree import build_requirements
    from app.schemas.knowledge import KnowledgeItem, PreInjectionResult
    from app.schemas.task import Slot, TaskContract

    contract = TaskContract(query="Last 7 days daily GMV", metrics=Slot(value=["GMV"]),
                            grain=Slot(value="day"), time_range=Slot(value="last_7_days"))
    item = KnowledgeItem(id="prior", kind="pair", origin="pair", title=contract.query,
                         content="grain=day", terms=["GMV"], asset_ids=["trade_daily"])
    pre = PreInjectionResult(injected=[item])
    assert all(n.covered for n in build_requirements(contract, pre))
    assert all(not n.covered for n in build_requirements(contract, PreInjectionResult()))
    contract.time_range.value = "last_90_days"
    assert all(not n.covered for n in build_requirements(contract, pre))


def test_integration_analyst_checks_unique_grouping_keys():
    from app.requirement_tree import combination_sources
    from app.schemas.recall import AssetMeta, CandidateAsset
    from app.schemas.workflow import RequirementNode

    node = RequirementNode(id="v", kind="view", axis="platform", basis="dimension", label="By platform")
    assets = {k: CandidateAsset(asset_id=k, name=k, meta=AssetMeta(
        grain="platform", primary_keys=["platform"], fields=["platform"])) for k in ("users", "clicks")}
    children = [{"users"}, {"clicks"}]
    assert combination_sources(node, children, assets) == {"users", "clicks"}
    assets["users"].meta.primary_keys.append("day")
    assert not combination_sources(node, children, assets)


def test_consolidated_custom_team_launches_only_the_assigned_member(client):
    run = client.post("/api/stage3", json=dict(query=Q, max_agents=3)).json()
    graph = max(run["plan"]["candidates"], key=lambda c: len(c["graph"]["nodes"]))["graph"]
    member = graph["nodes"][-1]["id"]
    graph["requirement_owners"] = {t: member for t in graph["requirement_owners"]}
    result = client.post("/api/stage4", json=dict(query=Q, graph=graph, run_id=run["run_id"])).json()
    assert [r["node_id"] for r in result["recall"]["role_reports"]] == [member]


@pytest.mark.parametrize("role", ["bi_asset_discovery", "lineage_discovery", "caliber_lookup", "dim_value_resolver"])
def test_classic_custom_member_can_own_and_run_a_requirement(client, role):
    run = client.post("/api/stage3", json=dict(query=Q, max_agents=4)).json()
    graph = run["plan"]["chosen"]["graph"]
    task = next(t for t in run["plan"]["requirements"] if not t["covered"] and t["kind"] == "leaf")
    graph["nodes"].append(dict(id="analyst-4", role=role, targets=[]))
    graph["requirement_owners"][task["id"]] = "analyst-4"
    req = dict(run_id=run["run_id"], graph=graph)
    evaluation = client.post("/api/plan/evaluate", json=req)
    evaluation.raise_for_status()
    assert evaluation.json()["feasible"]
    response = client.post("/api/stage4", json=dict(query=Q, **req))
    response.raise_for_status()
    result = response.json()["recall"]
    assert any(r["role"] == role and r["node_id"] == "analyst-4" for r in result["role_reports"])
    assert any(e["a"] == "analyst-4" and e["note"].startswith(task["label"] + " — ")
               for e in result["collab"]["events"] if e["kind"] == "check")


def test_sample_teams_follow_the_missing_evidence(client):
    body = client.post("/api/stage3", json=dict(query=Q, max_agents=4)).json()
    tree = body["plan"]["requirements"]
    teams = body["plan"]["candidates"]
    assert {frozenset(n["role"] for n in t["graph"]["nodes"]) for t in teams} == {
        frozenset({"bi_asset_discovery", "lineage_discovery"}),
        frozenset({"bi_asset_discovery", "omni_discovery"}),
        frozenset({"omni_discovery"}),
    }
    for team in teams:
        graph = team["graph"]
        members = {n["id"]: n["role"] for n in graph["nodes"]}
        roles = {k: members[v] for k, v in graph["requirement_owners"].items()}
        leaf_roles = {roles[t["id"]] for t in tree if t["kind"] == "leaf" and not t["covered"]}
        expected = "bi_asset_discovery" if "bi_asset_discovery" in members.values() else "omni_discovery"
        assert leaf_roles == {expected}
        for t in tree:
            if t["kind"] != "leaf" and not t["covered"]:
                assert roles[t["id"]] in {"lineage_discovery", "omni_discovery"}


def test_sample_views_use_selected_catalog_data(client):
    plan = client.post("/api/stage3", json=dict(query=Q, max_agents=4)).json()
    graph = plan["plan"]["chosen"]["graph"]
    req = dict(query=Q, run_id=plan["run_id"])
    client.post("/api/stage4", json=dict(**req, graph=graph)).raise_for_status()
    result = client.post("/api/stage5", json=req).json()
    sample = result["sample_views"]
    assert sample["start"] == "2026-11-17" and sample["end"] == "2026-11-23"
    assert len(sample["day"]) == 7
    assert sample["day"][0] == dict(key="2026-11-17", dau=190, ctr=0.05)
    assert len(sample["platform"]) == 2
    ios = next(r for r in sample["platform"] if r["key"] == "iOS")
    assert ios["dau"] == 130 and ios["ctr"] == pytest.approx(382 / 7000)


def test_sample_requires_both_selected_sources_and_matching_view_keys():
    from app.schemas.selection import AssetDecision, SelectionResult
    from app.services.demo_sample import compatible_sample_sources, selected_sample_views

    pick = AssetDecision(asset_id="app.user_active_d", role="primary", covers=["DAU"])
    assert selected_sample_views(SelectionResult(primary=[pick])) is None
    children = [("DAU", {"app.user_active_d"}), ("CTR", {"app.ad_perf_board_d"})]
    assert compatible_sample_sources("platform", children) == {"app.user_active_d", "app.ad_perf_board_d"}
    assert not compatible_sample_sources("week", children)
    assert not compatible_sample_sources("day", [children[0], ("CTR", {"dws.ad_ctr_m"})])


def test_classic_execution_returns_member_tasks_and_knowledge(client, monkeypatch):
    import importlib
    api = importlib.import_module("app.main")
    run = client.post("/api/stage3", json=dict(query=Q, max_agents=4)).json()
    graph = run["plan"]["chosen"]["graph"]
    graph["nodes"].append(dict(id="analyst-9", role="omni_discovery"))
    task = next(n["id"] for n in run["plan"]["requirements"] if not n["covered"] and n["kind"] == "leaf")
    graph["requirement_owners"][task] = "analyst-9"
    original = api.run_stage

    async def run_cached_plan(stage, ctx):
        assert not isinstance(stage, api.PlanningStage), "A confirmed plan should execute without replanning"
        return await original(stage, ctx)

    monkeypatch.setattr(api, "run_stage", run_cached_plan)
    req = dict(query=Q, run_id=run["run_id"])
    response = client.post("/api/stage4", json=dict(**req, graph=graph))
    response.raise_for_status()
    execution = response.json()
    members = execution["recall"]["collab"]["agents"]
    assert {a["agent_id"] for a in members} == set(graph["requirement_owners"].values())
    for a in members:
        expected = {k for k, v in graph["requirement_owners"].items() if v == a["agent_id"]}
        assert set(a["requirement_ids"]) == expected
        view = run["preinjection"]["views"]["recall." + a["role"]]
        assert a["knowledge_ids"] == view["item_ids"]
    selected = client.post("/api/stage5", json=req).json()
    assert selected["recall_reused"] and selected["recall"]["collab"]["agents"] == members
