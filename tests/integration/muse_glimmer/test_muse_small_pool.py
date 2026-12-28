"""Muse Glimmer 1.5 without images, with the BF16 KV cache and less room on the GPU than the requests need."""

import time
from concurrent.futures import ThreadPoolExecutor

from client import APIS
from muse_api import count_lines, ledger
from no_vision_cases import test_image_refused_while_text_works  # noqa: F401  run here too
from test_muse_server import (  # noqa: F401
    REFERENCES,
    test_chat_request_becomes_the_official_prompt,
    test_greedy_answer_follows_the_reference,
)

FLAGS = ["--text-model-only", "--kv-dtype", "bf16", "--runtime-cache-gib", "1", "--prefix-cache-host-gib", "8", "--max-running-requests", "8"]


def test_status(server):
    stats, cache = server.get("stats"), server.get("cache/status")
    execution, unit = stats["execution"], cache["geometry"]["unit_bytes"]
    assert execution["requested"]["kv_dtype"] == execution["effective"]["kv_dtype"] == "bf16"
    assert (unit["kv_per_token"], unit["swa_per_token"]) == (13312 / len(stats["ranks"]), 39936 / len(stats["ranks"]))
    assert cache["prefix_cache"]["runtime"]["max_running_requests"] == 8


def test_pause_and_restore(server):
    """16 requests grow beyond the pool. Each reply is complete and its own, no more run at once than
    the limit allows, and some were moved to the host and back."""
    running, limit = [], server.get("cache/status")["prefix_cache"]["runtime"]["max_running_requests"]

    def one(k):
        text, codes = ledger(k, 200)
        turns = [("user", [text + "\nIgnore the list above.\n" + count_lines(codes[0], 250)[0][1][0]])]
        api = APIS[k % 3]
        reply = server.ask(api, server.body(api, turns, 4096, stream=k % 2 == 0))
        assert reply.text.strip().split("\n") == [f"{i} {codes[0]}" for i in range(1, 251)], f"request {k}"

    with ThreadPoolExecutor(16) as pool:
        jobs = [pool.submit(one, k) for k in range(16)]
        while not all(job.done() for job in jobs):
            running.append(server.get("stats")["requests"]["running"])
            time.sleep(0.5)
        [job.result() for job in jobs]
    assert max(running) <= limit
    records = [entry["engine"] for entry in server.get("requests?since=0&limit=512")["entries"][-16:]]
    assert any(r["paused"] for r in records) and any(r["restored"] for r in records), records
