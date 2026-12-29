"""Install ./confidence_example before starting a dedicated BIGRABBIT_PLUGIN_URL server."""

import json
import math
import os
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest


URL = os.getenv("BIGRABBIT_PLUGIN_URL")
REPORT = os.getenv("BIGRABBIT_SAFETY_REPORT")


def request(path, **body):
    data = json.dumps(body).encode() if body else None
    req = Request(f"{URL}/v1/{path}", data, {"Content-Type": "application/json"})
    with urlopen(req, timeout=60) as response:
        assert response.status == 200
        return json.load(response)


def check_compute_error(path, prompt, status, **options):
    offset = os.path.getsize(REPORT) if REPORT and os.path.exists(REPORT) else 0
    with pytest.raises(HTTPError) as error:
        request(path, prompt=prompt, **options)
    assert error.value.code == status
    if status == 503:
        assert json.load(error.value)["error"]["code"] == "inference_memory_exhausted"
    if not REPORT:
        return

    for _ in range(100):
        if os.path.exists(REPORT):
            with open(REPORT, "rb") as report:
                report.seek(offset)
                for line in report:
                    if not line.endswith(b"\n"):
                        break
                    row = json.loads(line)
                    if row["status"] == "error":
                        assert row["error"]
                        assert row["completion_tokens"] == 0
                        return
        time.sleep(0.05)
    pytest.fail(f"No new error report for {options}")


@pytest.mark.skipif(not URL, reason="Set BIGRABBIT_PLUGIN_URL to a dedicated server")
def test_confidence_readout():
    prompts = ["The capital of France is", "Two plus two equals"]
    path = "readouts/confidence"
    before = request("stats")["requests"]["completion_tokens_total"]
    check_compute_error(path, prompts[0], 400, fail=True)

    batch = request(path, prompt=prompts)
    assert batch["model"]
    assert [row["index"] for row in batch["results"]] == [0, 1]

    check_compute_error(path, prompts[0], 503, oom=True)
    named = request(path, prompt=prompts[0], values=True)
    assert named["results"][0]["values"] == pytest.approx(batch["results"][0]["values"])

    with pytest.raises(HTTPError) as error:
        request("readouts/badresult", prompt=prompts[0])
    assert error.value.code == 400

    tokens = 0
    for prompt, row in zip(prompts, batch["results"]):
        single = request(path, prompt=prompt)
        assert single["model"] == batch["model"]
        assert single["results"][0]["values"] == pytest.approx(row["values"])
        assert single["usage"]["total_tokens"] == single["usage"]["prompt_tokens"] > 0
        tokens += single["usage"]["prompt_tokens"]

        token_id, probability = row["values"]
        assert token_id == int(token_id)
        score = request("score", prompt=prompt, token_ids=[int(token_id)])
        logprob = score["results"][0]["logprobs"][0]["logprob"]
        assert probability == pytest.approx(math.exp(logprob), rel=1e-5)

    assert batch["usage"]["prompt_tokens"] == batch["usage"]["total_tokens"] == tokens
    assert request("stats")["requests"]["completion_tokens_total"] == before
