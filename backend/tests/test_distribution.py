"""Exercise the distribution with unrelated deployment variables present."""
import socket

from fastapi.testclient import TestClient

from app.deps import build_default_deps
from app.llm_client import NullLLM
from app.main import create_app
from app.settings import Settings


def test_release_uses_only_bundled_fixtures(monkeypatch, tmp_path):
    alternate = tmp_path / "other.jsonl"
    alternate.write_text("unrelated input")
    for key, value in {
        "DEMO_MODE": "false",
        "PAIR_STORE_PATH": str(alternate),
        "PAIR_STORE_BACKEND": "jsonl",
        "CONTEXT_QUERY_ENABLED": "true",
        "RECALL_CHANNELS_ENABLED": "true",
        "UI_HTML_PATH": str(alternate),
    }.items():
        monkeypatch.setenv(key, value)

    def deny_network(*args, **kwargs):
        raise AssertionError("The application attempted an outbound connection")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
    deps = build_default_deps(Settings())
    assert isinstance(deps.llm, NullLLM)
    assert {p.pair_id for p in deps.pair_store.all()} == {f"seed_{i}" for i in range(1, 7)}
    with TestClient(create_app(deps)) as client:
        assert client.get("/api/health").json()["demo"] is True
        assert "window.DD_DEMO=true" in client.get("/").text
        for path in ("/api/me", "/api/cookie/fetch", "/api/pairs", "/api/prompts/selection"):
            assert client.get(path).status_code == 404
        response = client.post("/api/stage5", json={"query": "Last 30 days CTR by platform"})
        response.raise_for_status()
        assert response.json()["selection"]["primary"][0]["asset_id"] == "app.ad_perf_board_d"
    assert alternate.read_text() == "unrelated input"
