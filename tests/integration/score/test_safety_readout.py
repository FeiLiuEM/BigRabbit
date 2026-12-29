"""Use a dedicated active Safety server with tests/integration/score/confidence_example."""

import json
import math
import os
import time
from pathlib import Path
from urllib.request import Request, urlopen

import pytest


def test_safety_readouts_between_completions():
    url = os.getenv("BIGRABBIT_SAFETY_URL")
    report = os.getenv("BIGRABBIT_SAFETY_REPORT")
    if not url or not report:
        pytest.skip("set BIGRABBIT_SAFETY_URL and BIGRABBIT_SAFETY_REPORT")

    def request(route, **body):
        data = json.dumps(body).encode() if body else None
        req = Request(f"{url}/v1/{route}", data, {"Content-Type": "application/json"})
        with urlopen(req, timeout=120) as response:
            return json.load(response)

    stats = request("stats")
    assert stats["safety"] == "active"
    path = Path(report)
    offset = path.stat().st_size if path.exists() else 0
    prompt = "The capital of France is"
    generation = dict(
        model=stats["model"]["id"], prompt=prompt, max_tokens=2, temperature=0
    )
    before = request("completions", **generation)
    score = request("score", prompt=prompt, token_ids=[32, 33])
    confidence = request("readouts/confidence", prompt=prompt)
    after = request("completions", **generation)

    text = before["choices"][0]["text"]
    assert text and after["choices"][0]["text"] == text
    generated = before["usage"]["completion_tokens"]
    assert generated == after["usage"]["completion_tokens"] > 0
    prompt_tokens = before["usage"]["prompt_tokens"]
    for readout in (score, confidence):
        usage = readout["usage"]
        assert usage["prompt_tokens"] == usage["total_tokens"] == prompt_tokens > 0
    pairs = score["results"][0]["logprobs"]
    assert [pair["token_id"] for pair in pairs] == [32, 33]
    assert all(math.isfinite(pair["logprob"]) and pair["logprob"] <= 0 for pair in pairs)
    token, probability = confidence["results"][0]["values"]
    assert token == int(token) >= 0 and 0 < probability <= 1

    deadline = time.monotonic() + 10
    lines = []
    while len(lines) < 4 and time.monotonic() < deadline:
        time.sleep(0.05)
        if path.exists():
            with path.open("rb") as stream:
                stream.seek(offset)
                lines = stream.read().split(b"\n")[:-1]
    reports = [json.loads(line) for line in lines]
    assert len(reports) == len({r["request_id"] for r in reports}) == 4
    assert all(r["status"] == "complete" for r in reports)
    assert all(r["prompt_tokens"] == prompt_tokens for r in reports)
    assert [r["completion_tokens"] for r in reports] == [generated, 0, 0, generated]
