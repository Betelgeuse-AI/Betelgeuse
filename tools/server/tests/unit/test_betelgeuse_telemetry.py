import pytest
from utils import ServerPreset


@pytest.fixture
def server():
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
    assert telemetry["model"]["name"] == "tinyllama-2"
    assert telemetry["model"]["context_capacity_tokens"] > 0
    assert telemetry["context"]["active_tokens"] == 0
    assert telemetry["performance"]["prompt_tokens_per_second"] >= 0
    assert telemetry["performance"]["generation_tokens_per_second"] >= 0
    assert telemetry["memory"]["vram"]["available"] is False
    assert telemetry["memory"]["vram"]["used_bytes"] is None
    assert telemetry["backend"]["name"] == "llama.cpp"
    assert telemetry["speculative"]["methods"] == []
    assert telemetry["mla"]["available"] is False


def test_betelgeuse_telemetry_tracks_generation(server):
    server.make_request("POST", "/completion", data={"prompt": "A short test", "n_predict": 4})
    response = server.make_request("GET", "/v1/betelgeuse/telemetry")
    assert response.status_code == 200
    telemetry = response.body

    assert telemetry["performance"]["prompt_tokens_total"] > 0
    assert telemetry["performance"]["generated_tokens_total"] > 0
    assert telemetry["server"]["active_requests"] == 0
