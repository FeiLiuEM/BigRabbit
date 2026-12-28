import json
import os
from urllib.request import Request, urlopen
from uuid import uuid4

import pytest

ANSWER = "<|start|>assistant to=user<|message|>"


@pytest.fixture(scope="module")
def glimmer():
    url = os.getenv("BIGRABBIT_GLIMMER_URL", "").rstrip("/")
    if not url:
        pytest.skip("Set BIGRABBIT_GLIMMER_URL to a running Glimmer server")
    with urlopen(url + "/v1/models", timeout=10) as response:
        return url, json.load(response)["data"][0]["id"]


@pytest.mark.parametrize(
    "suffix",
    ["", "First,", "Done.<|eom|>" + ANSWER + "The answer is"],
    ids=["channel", "prefill", "already-answering"],
)
@pytest.mark.parametrize("budget", [1, None], ids=["one", "default"])
def test_raw_self_to_user(glimmer, suffix, budget):
    url, model = glimmer
    payload = {
        "model": model,
        "prompt": (
            "<|start|>user<|message|>What is 173 * 499? Give the number alone."
            "<|eom|><|start|>assistant to=self<|message|>" + suffix
        ),
        "max_tokens": 64,
        "temperature": 0,
        "cache_group": uuid4().hex,
        "skip_special_tokens": False,
    }
    if budget is not None:
        payload["thinking_budget"] = budget
    request = Request(
        url + "/v1/completions", json.dumps(payload).encode(), {"Content-Type": "application/json"}
    )
    with urlopen(request, timeout=120) as response:
        text = json.load(response)["choices"][0]["text"]
    if suffix.count(ANSWER) + text.count(ANSWER) != 1:
        pytest.fail("Expected exactly one transition to the user channel", pytrace=False)
    if not text.rpartition(ANSWER)[2].split("<|", 1)[0].strip():
        pytest.fail("Empty answer in the user channel", pytrace=False)
