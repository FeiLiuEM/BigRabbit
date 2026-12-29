"""Install tests/integration/score/readout_faults and docs/examples/topk before serving."""

import os

import pytest


@pytest.fixture
def server():
    url = os.environ.get("BR_READOUT_TEST_URL")
    if not url:
        pytest.skip("Set BR_READOUT_TEST_URL to a dedicated server with faults and topk installed")
    import httpx

    with httpx.Client(base_url=url, timeout=60) as client:
        yield client


@pytest.mark.parametrize("stage", ["arguments", "result"])
@pytest.mark.parametrize(
    "exception,status", [("RuntimeError", 500), ("TypeError", 500), ("ValueError", 400)]
)
def test_readout_failure_and_recovery(server, stage, exception, status):
    prompt = "The capital of France is"
    response = server.post(
        "/v1/readouts/faults", json={"prompt": prompt, "stage": stage, "exception": exception}
    )
    assert response.status_code == status, response.text
    if status == 500:
        assert response.json()["error"]["code"] == "readout_failed"

    topk = server.post("/v1/readouts/topk", json={"prompt": prompt, "k": 1})
    assert topk.status_code == 200, topk.text
    token = topk.json()["results"][0]["topk"][0]["token_id"]
    score = server.post("/v1/score", json={"prompt": prompt, "token_ids": [token]})
    assert score.status_code == 200, score.text
    assert score.json()["results"][0]["logprobs"][0]["token_id"] == token


def test_server_assigns_readout_indices(server):
    response = server.post("/v1/readouts/faults", json={"prompt": ["First", "Second question"]})
    assert response.status_code == 200, response.text
    assert [(r["index"], r["row"]) for r in response.json()["results"]] == [(0, 0), (1, 1)]
