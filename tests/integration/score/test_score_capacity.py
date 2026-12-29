"""Set BIGRABBIT_TIGHT_URL to an idle Qwen4-35B-A3B UD-Q4_K_XL server root.

On an RTX 4090, start br serve with the model and these options:
    --max-seq-len-override 16384 --cache-type naive --moe-cache-size 4096
    --runtime-cache-gib 0.16 --max-prefill-length 8192 --max-running-requests 1
    --speculative-method none --cuda-graph-max-bs 0 --kv-placement kv-hybrid
    --prefix-cache-host-gib 4 --batching-policy wave
"""

import json
import os
from urllib.request import Request, urlopen

import pytest


URL = os.getenv("BIGRABBIT_TIGHT_URL")


@pytest.mark.skipif(not URL, reason="requires a server with a small runtime cache")
def test_score_capacity():
    def post(route, **body):
        req = Request(
            f"{URL.rstrip('/')}/v1/{route}",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=180) as response:
            return json.load(response)

    def complete(prompt):
        return post("completions", model="local", prompt=prompt, max_tokens=1, temperature=0)

    prompt = "cat" + " cat" * 8199
    assert 8192 < complete(prompt)["usage"]["prompt_tokens"] < 16384
    ids = [33, 32, 33]

    def score():
        return post("score", prompt=prompt, token_ids=ids)["results"][0]["logprobs"]

    first = score()
    assert [item["token_id"] for item in first] == ids
    assert first[0]["logprob"] == first[2]["logprob"]
    assert score() == first
    assert complete("The capital of France is")["choices"]
