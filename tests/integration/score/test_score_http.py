"""Set BIGRABBIT_URL to the root URL of an otherwise idle server."""

import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

import pytest


URL = os.getenv("BIGRABBIT_URL", "").rstrip("/")
pytestmark = pytest.mark.skipif(not URL, reason="requires BIGRABBIT_URL")
TOOL_PROMPT = (
    "<|im_start|>system\nChoose a tool by name. Available tools are "
    "weather_forecast(city), local_time(city), and convert_units(value, unit)."
    " Reply with the tool name only.<|im_end|>\n"
    "<|im_start|>user\nWhat time is it in Shanghai?<|im_end|>\n"
    "<|im_start|>assistant\nlocal_time<|im_end|>\n"
    "<|im_start|>user\nWill it rain in Shanghai tomorrow?<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def request_json(endpoint, **body):
    request = Request(
        f"{URL}/v1/{endpoint}",
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=120) as response:
        return json.load(response)


def output_counts():
    counts = request_json("stats")["requests"]
    return counts["engine_output_tokens_total"], counts["completion_tokens_total"]


def check_scores(response, expected_ids):
    usage = response["usage"]
    assert usage["prompt_tokens"] == usage["total_tokens"] > 0
    rows = response["results"]
    assert [row["index"] for row in rows] == list(range(len(expected_ids)))
    scores = []
    for row, ids in zip(rows, expected_ids):
        entries = row["logprobs"]
        assert [entry["token_id"] for entry in entries] == ids
        values = [entry["logprob"] for entry in entries]
        assert all(isinstance(v, float) and math.isfinite(v) and v <= 0 for v in values)
        scores.append(values)
    return scores


def test_order_duplicates_and_usage():
    model = request_json("models")["data"][0]["id"]
    before = output_counts()
    first = request_json("score", prompt="2 + 2 =", token_ids=[19])
    assert first["model"] == model
    [[single]] = check_scores(first, [[19]])
    assert single < 0  # Normalizing over one requested token would give zero.

    prompts = ["The capital of France is", "2 + 2 ="]
    ids = [[7, 3], [19, 4, 19]]
    batch = request_json("score", model=model, prompt=prompts, token_ids=ids)
    assert batch["model"] == model
    (a, b), (c, _, d) = check_scores(batch, ids)
    assert c == d == single
    other = request_json("score", prompt=prompts[0], token_ids=[3, 7])
    assert check_scores(other, [[3, 7]]) == [[b, a]]
    assert batch["usage"]["prompt_tokens"] == (
        first["usage"]["prompt_tokens"] + other["usage"]["prompt_tokens"]
    )
    after = output_counts()
    assert after == before or (before[0] is None and after == (0, before[1]))


def test_batch_and_candidate_limits():
    ids = [list(range(256))] + [[i] for i in range(63)]
    result = request_json("score", prompt=["Example"] * 64, token_ids=ids)
    check_scores(result, ids)


@pytest.mark.parametrize(
    "prompt, ids",
    [
        ("", [1]),
        ([], []),
        ("x", []),
        ("x", [-1]),
        ("x", [1_000_000_000]),
        ("x", [True]),
        ("x", [1.0]),
        ("x", ["1"]),
        ("x", 1),
        ("x", [1] * 257),
        (["x", "y"], [1, 2]),
        (["x", "y"], [[1]]),
        (["x", "y"], [[1], []]),
        (["x"] * 65, [[1]] * 65),
    ],
)
def test_invalid_input(prompt, ids):
    with pytest.raises(HTTPError) as error:
        request_json("score", prompt=prompt, token_ids=ids)
    assert 400 <= error.value.code < 500


def test_repeat_and_concurrent_generation():
    ids = [42, 11, 42, 5]
    prompt = dict(prompt=TOOL_PROMPT, cache_group=uuid4().hex)

    def score():
        result = request_json("score", token_ids=ids, **prompt)
        check_scores(result, [ids])
        return result

    def generate():
        result = request_json("completions", model=model, max_tokens=8, **prompt)
        assert isinstance(result["choices"][0]["text"], str)

    cursor = request_json("requests?since=0&limit=512")["next_cursor"]
    cold = score()
    assert score() == cold
    model = cold["model"]
    generate()
    warm = score()
    assert score() == warm
    with ThreadPoolExecutor(max_workers=4) as pool:
        generation = pool.submit(generate)
        requests = [pool.submit(score) for _ in range(3)]
        for future in requests:
            assert future.result() == warm
        generation.result()
    generate()

    entries = request_json(f"requests?since={cursor}&limit=100")["entries"]
    scores = [e for e in entries if e["path"] == "/v1/score"]
    initial, concurrent, repeated = (
        e["cached_prompt_tokens"] for e in entries if e["path"] == "/v1/completions"
    )
    # Repeated generation establishes the reusable prefix, including zero with caching off.
    assert initial == 0
    assert concurrent == repeated
    assert [e["cached_prompt_tokens"] for e in scores] == [0, 0] + [repeated] * 5
    for entry in scores:
        assert entry["completion_tokens"] == 0
        suffix = entry["prompt_tokens"] - entry["cached_prompt_tokens"]
        assert entry["prefill_tokens"] == entry["engine"]["computed_tokens"] == suffix
