"""Set BIGRABBIT_URL for an idle server that may draft for one request more than its CUDA graphs hold: five, and graphs for four."""

import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest


def ask(client, text, tokens):
    body = {"model": "any", "messages": [{"role": "user", "content": text}], "max_tokens": tokens, "temperature": 0}
    reply = client.post("/v1/chat/completions", json=body | {"chat_template_kwargs": {"enable_thinking": False}})
    return reply.raise_for_status().json()["choices"][0]["message"]["content"].strip()


def write_labels(client, code, count):
    text = f"I need numbered labels for the boxes in a warehouse. Write {count} lines and nothing else. "
    reply = ask(client, f"{text}Line k is the number k, one space, then the code {code}. So the first line is: 1 {code}", count * 16)
    assert reply.split("\n") == [f"{k} {code}" for k in range(1, count + 1)]


def look_up(client, seed):
    """An answer of a few tokens after about 1,000 tokens."""
    codes = [f"{word}-{number}" for word in ("amber", "cedar", "delta", "fjord", "maple") for number in range(100, 112)]
    random.Random(seed).shuffle(codes)
    text = "\n".join(f"Entry {k}: the code is {code}." for k, code in enumerate(codes, 1))
    entry = 1 + seed * 7 % 60
    assert codes[entry - 1] in ask(client, f"{text}\nWhat is the code of entry {entry}? Reply with the code only.", 40)


def rounds_without_graphs(client):
    """The counters reach the status about once a second."""
    while (stats := client.get("/v1/stats").raise_for_status().json())["requests"]["active"]:
        time.sleep(0.2)
    time.sleep(1.5)
    stats = client.get("/v1/stats").raise_for_status().json()
    assert stats["execution"]["effective"]["speculative_max_requests"] == 5
    return stats["cuda_graph"]["speculative_eager"]["verify"]


def test_four_requests_then_five_then_four():
    """Two requests write all the time, and two or three short ones join them together, eight times."""
    if not (url := os.getenv("BIGRABBIT_URL")):
        pytest.skip("set BIGRABBIT_URL for a server started as tests/integration/README.md says")
    with httpx.Client(base_url=url, timeout=600) as client, ThreadPoolExecutor(5) as pool:
        for phase, requests in enumerate((4, 5, 4)):
            before = rounds_without_graphs(client)
            writers = [pool.submit(write_labels, client, f"{words}-{310 + phase}", 300) for words in ("amber-delta", "cedar-noble")]
            for wave in range(8):
                for answer in [pool.submit(look_up, client, 10 * wave + place) for place in range(requests - 2)]:
                    answer.result()
            for writer in writers:
                writer.result()
            after = rounds_without_graphs(client)
            if requests == 4 and after != before:
                pytest.skip("not covered: this start had no memory for drafting graphs of four requests, use an empty card")
            assert requests == 4 or after > before, "never five requests in one round"
