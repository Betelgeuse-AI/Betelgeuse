import json

import pytest
from utils import ServerPreset


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    instance = ServerPreset.tinyllama2()
    instance.server_metrics = False
    instance.start()
    try:
        yield instance
    finally:
        instance.stop()


def test_betelgeuse_telemetry_reports_available_fields(server):
    response = server.make_request("GET", "/betelgeuse/telemetry")
    assert response.status_code == 200
    telemetry = response.body

    assert telemetry["schema_version"] == 1
    assert telemetry["server"]["state"] == "idle"
    assert telemetry["server"]["active_requests"] == 0
    assert telemetry["server"]["version"] == "0.9.0"
    assert telemetry["model"]["name"] == "tinyllama-2"
    assert telemetry["model"]["context_capacity_tokens"] > 0
    assert telemetry["context"]["active_tokens"] == 0
    assert telemetry["performance"]["prompt_tokens_per_second"] >= 0
    assert telemetry["performance"]["generation_tokens_per_second"] >= 0
    assert telemetry["memory"]["vram"]["available"] is False
    assert telemetry["memory"]["vram"]["used_bytes"] is None
    assert telemetry["backend"]["name"] == "llama.cpp"
    assert telemetry["speculative"]["methods"] == []
    assert telemetry["speculative"]["speed_comparison_basis"] is None
    assert telemetry["mla"]["available"] is False
    assert telemetry["recent_requests"] == []


def test_betelgeuse_telemetry_tracks_generation(server):
    server.make_request("POST", "/completion", data={"prompt": "A short test", "n_predict": 4})
    response = server.make_request("GET", "/v1/betelgeuse/telemetry")
    assert response.status_code == 200
    telemetry = response.body

    assert telemetry["performance"]["prompt_tokens_total"] > 0
    assert telemetry["performance"]["generated_tokens_total"] > 0
    assert telemetry["server"]["active_requests"] == 0
    assert telemetry["context"]["active_tokens"] == sum(slot["context_tokens"] for slot in telemetry["slots"])

    recent = telemetry["recent_requests"]
    assert len(recent) == 1
    assert recent[0]["prompt_tokens"] > 0
    assert recent[0]["generated_tokens"] == 4
    assert recent[0]["stop"] == "limit"
    assert recent[0]["finished_at_ms"] > 0

    server.make_request("POST", "/completion", data={"prompt": "Another test", "n_predict": 2})
    recent = server.make_request("GET", "/betelgeuse/telemetry").body["recent_requests"]
    assert [r["generated_tokens"] for r in recent] == [2, 4]  # newest first


def test_betelgeuse_dashboard_and_startup_profile(server, tmp_path):
    dashboard = server.make_request("GET", "/betelgeuse")
    assert dashboard.status_code == 200
    assert "Betelgeuse / Inference monitor" in dashboard.body

    response = server.make_request(
        "POST", "/betelgeuse/telemetry/profile", data={"speculative_method": "ngram-mod"}
    )
    assert response.status_code == 200
    assert response.body["saved"] is True
    assert response.body["restart_required"] is True

    profile = tmp_path / "betelgeuse" / "server-profile.json"
    assert profile.is_file()
    saved_profile = json.loads(profile.read_text(encoding="utf-8"))
    assert saved_profile["schema_version"] == 2
    assert saved_profile["speculative_method"] == "ngram-mod"
    assert saved_profile["model_path"]

    telemetry = server.make_request("GET", "/betelgeuse/telemetry").body
    assert telemetry["speculative"]["configured_method"] == "ngram-mod"
    assert telemetry["speculative"]["restart_required"] is True
