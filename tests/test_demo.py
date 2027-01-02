import json
import threading
import urllib.error
import urllib.request

import pytest

from canifinetune.demo import demo_estimate, make_server
from canifinetune.estimator.memory import EstimateRequest, estimate


def test_demo_calls_same_offline_core():
    result = demo_estimate(
        {
            "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
            "gpu_vram_gb": 16,
            "available_vram_gb": 8,
            "seq_len": 512,
        }
    )
    expected = estimate(
        EstimateRequest(
            model_id="Qwen/Qwen2.5-1.5B-Instruct",
            gpu_vram_gb=16,
            available_vram_gb=8,
            seq_len=512,
            use_network=False,
        )
    )
    assert result["memory"] == expected.memory.model_dump()
    assert result["feasible"] == expected.feasible
    assert "--available-vram-gb 8.0" in result["command"]


def test_chunked_estimate_does_not_offer_a_stock_recipe():
    payload = {"model_id": "Qwen/Qwen2.5-7B-Instruct", "seq_len": 4096}
    chunked = demo_estimate({**payload, "loss_backend": "chunked"})
    assert "--loss-backend chunked" in chunked["command"]
    assert chunked["recipe_command"].startswith("#")
    assert "chunked" in chunked["recipe_command"]
    assert demo_estimate(payload)["recipe_command"].startswith("canifinetune recipe ")


def test_demo_supports_v060_tasks_and_liger():
    liger = demo_estimate(
        {
            "model_id": "Qwen/Qwen2.5-7B-Instruct",
            "gpu_vram_gb": 24,
            "seq_len": 2048,
            "loss_backend": "liger",
        }
    )
    assert "--loss-backend liger" in liger["command"]
    assert "--liger" in liger["recipe_command"]
    assert liger["memory"]["logits_gb"] < 0.5

    grpo = demo_estimate(
        {
            "model_id": "Qwen/Qwen2.5-7B-Instruct",
            "task": "grpo",
            "grpo_group_size": 8,
            "gpu_vram_gb": 24,
        }
    )
    assert "--task grpo" in grpo["command"]
    assert "--grpo-group-size 8" in grpo["command"]
    assert grpo["memory"]["kv_cache_gb"] > 0
    assert grpo["recipe_command"].startswith("# Generated recipes cover SFT")


@pytest.mark.parametrize(
    "payload",
    [
        {"model_id": ""},
        {"model_id": "http://internal/secret"},
        {"model_id": "<script>"},
        {"model_id": "Qwen/Qwen2.5-0.5B-Instruct", "seq_len": 0},
    ],
)
def test_invalid_demo_input(payload):
    with pytest.raises(ValueError):
        demo_estimate(payload)


def test_local_http_serves_resources_and_rejects_remote_origin():
    server = make_server(0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        for path in ("/", "/demo.js", "/demo.css", "/api/models"):
            with urllib.request.urlopen(base + path) as response:
                assert response.status == 200
                assert response.read()
        request = urllib.request.Request(
            base + "/api/estimate",
            data=json.dumps({"model_id": "Qwen/Qwen2.5-0.5B-Instruct"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request) as response:
            assert json.load(response)["memory"]["total_estimated_gb"] > 0
        request.add_header("Origin", "https://untrusted.example")
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request)
        assert error.value.code == 403
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
