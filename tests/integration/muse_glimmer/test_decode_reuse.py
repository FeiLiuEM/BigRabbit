"""Run against an idle text service with no speculation, context >= 2304.

BR_MUSE_DECODE_URL=http://127.0.0.1:1919 python -m pytest -q test_decode_reuse.py

For both CUDA graphs and eager decode use --concurrency-control off
--max-running-requests 4 --cuda-graph-max-bs 2. Use 0 for an eager reference.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

import pytest


URL = os.getenv("BR_MUSE_DECODE_URL", "").rstrip("/")
LABELS = ("red", "blue sky", "green leaves on a tree", "yellow flowers in a sunny field")


def api(path, body=None):
    data = json.dumps(body).encode() if body else None
    request = Request(URL + path, data, {"Content-Type": "application/json"})
    with urlopen(request, timeout=300) as response:
        return json.load(response)


@pytest.mark.skipif(not URL, reason="requires a dedicated BR_MUSE_DECODE_URL")
def test_decode_reuse():
    assert api("/health")["status"] == "ok"
    model = api("/v1/models")["data"][0]["id"]
    before = api("/v1/stats")

    def ask(i, padding, limit=96):
        prompt = "Log:" + " ok" * padding + f"\nCopy only this label verbatim: {LABELS[i]}"
        reply = api(
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "reasoning_effort": "low",
                "thinking_budget": min(64, limit),
                "max_tokens": limit,
            },
        )
        usage = reply["usage"]
        return {
            "id": reply["id"],
            "case": i,
            "answer": reply["choices"][0]["message"]["content"],
            "prompt": usage["prompt_tokens"],
            "output": usage["completion_tokens"],
        }

    # Measure the actual chat template overhead before positioning the first decode.
    window = 2048
    base = 256 + window - 3 - ask(0, 256, 1)["prompt"]

    def run(i):
        return ask(i, base + (0, -128, 8, 64)[i])

    serial = list(map(run, range(4)))
    with ThreadPoolExecutor(4) as pool:
        mixed = list(pool.map(run, (3, 0, 2, 1, 0, 3)))

    after = api("/v1/stats")
    graph = after["cuda_graph"]
    records = api("/v1/requests?since=0&limit=512")["entries"]
    by_id = {r["id"]: r for r in records}
    for row in serial + mixed:
        record = by_id[row.pop("id")]
        row["cached"] = record["cached_prompt_tokens"]
        for key in ("graph_steps", "eager_steps"):
            row[key] = record["engine"][key]
        assert 0 < row["output"] <= 96, row
        assert LABELS[row["case"]].split()[0] in (row["answer"] or "").casefold(), row

    for row in mixed:
        reference = serial[row["case"]]
        assert row["prompt"] == reference["prompt"]
        assert row["answer"] == reference["answer"], f"case {row['case']}"

    crossing = serial[0]
    assert crossing["prompt"] < window < crossing["prompt"] + crossing["output"]
    assert serial[1]["prompt"] + serial[1]["output"] < window < serial[2]["prompt"]
    assert any(row["cached"] for row in mixed), "no prefix cache hits"
    assert after["requests"]["failed"] == before["requests"]["failed"]
    assert "prefix_cache" in api("/v1/cache/status")
    sizes = after["execution"]["effective"]["cuda_graph"]["batch_sizes"]
    if graph["enabled"]:
        assert graph["target_decode"] > before["cuda_graph"]["target_decode"]
        assert crossing["graph_steps"] > 0
        assert any(row["graph_steps"] for row in mixed)
        if max(sizes) > 1:

            def multi_replays(snapshot):
                shapes = snapshot["cuda_graph"]["replay_shapes"]
                return sum(s["replays"] for s in shapes if s["batch_size"] > 1)

            assert multi_replays(after) > multi_replays(before)
    if max(sizes, default=0) < 4:
        assert any(row["eager_steps"] for row in mixed), "no eager decode steps"
