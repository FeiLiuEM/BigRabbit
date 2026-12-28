"""Concurrency control of a running server, as docs/cli.md and docs/monitoring.md describe it.

Every test starts a server of its own and runs only when its model is named:
  BIGRABBIT_TEST_MODEL        a model without offloaded experts
  BIGRABBIT_TEST_FLASH_MODEL  Qwen3.8-Flash-Next, which offloads its experts
"""

import json
import math
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import httpx
import pytest

MODEL, FLASH = "BIGRABBIT_TEST_MODEL", "BIGRABBIT_TEST_FLASH_MODEL"
NEW_TOKENS = 1500
AT_REST = {"phase": "fixed", "rounds": 0, "halvings": 0, "paused": 0, "history": []}


@contextmanager
def serve(variable, *flags):
    """The base URL of a server for the model that the environment variable names."""
    model = os.environ.get(variable)
    if not model:
        pytest.skip(f"{variable} names no model")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    process = subprocess.Popen([sys.executable, "-m", "bigrabbit.cli", "serve", "--model", model, "--port", str(port), "--safety-config", "off", *flags],
                               start_new_session=True)
    try:
        end = time.monotonic() + 1200
        while not healthy(base):
            assert process.poll() is None, f"the server ended with {process.returncode}"
            assert time.monotonic() < end, "the server is not ready after 20 minutes"
            time.sleep(2)
        yield base
    finally:
        process.terminate()
        process.wait(120)
        while alive(process.pid):       # its worker holds the GPU memory that the next server needs
            time.sleep(1)


def alive(session):
    try:
        os.killpg(session, 0)
    except ProcessLookupError:
        return False
    return True


def healthy(base):
    try:
        return httpx.get(f"{base}/health").json()["status"] == "ok"
    except httpx.TransportError:
        return False


def stats(base):
    return httpx.get(f"{base}/v1/stats", timeout=30).json()


def control(base):
    return (stats(base)["scheduling"] or {}).get("concurrency") or {}


def runtime(base):
    return httpx.get(f"{base}/v1/cache/status", timeout=30).json()["prefix_cache"]["runtime"]


def replays(base, size):
    """Decode steps so far that ran as a graph with this many requests."""
    return sum(s["replays"] for s in stats(base)["cuda_graph"]["replay_shapes"] if (s["phase"], s["batch_size"]) == ("target_decode", size))


def load(base, requests, words=30, until=lambda sample: False):
    """Sends all requests at once, NEW_TOKENS tokens each, and closes them early when until(sample) holds. Returns one sample
    of /v1/stats per half second and the engine's report on every request."""
    samples, stop, cursor = [], threading.Event(), records(base, 0)[1]

    def one(k):
        """Reads without looking at the text, because hundreds of streams would be too much for one Python process."""
        body = json.dumps({"prompt": f"{uuid.uuid4()} " + "river stone cloud " * (words // 3), "max_tokens": NEW_TOKENS, "ignore_eos": True}).encode()
        with socket.create_connection(("127.0.0.1", int(base.rpartition(":")[2]))) as stream:
            stream.sendall(b"POST /generate HTTP/1.1\r\nHost: test\r\nConnection: close\r\nContent-Type: application/json\r\n"
                           b"Content-Length: %d\r\n\r\n" % len(body) + body)
            while stream.recv(65536) and not stop.is_set():
                pass

    with ThreadPoolExecutor(requests) as pool:
        jobs = [pool.submit(one, k) for k in range(requests)]
        while not all(job.done() for job in jobs):
            now = stats(base)
            samples.append({"tokens": now["requests"]["engine_output_tokens_total"], "aimd": now["scheduling"]["concurrency"].get("aimd")})
            if until(samples[-1]):
                stop.set()
            time.sleep(0.5)
        for job in jobs:
            job.result()
    end = time.monotonic() + 60
    while stats(base)["requests"]["active"] or any(e["engine_pending"] for e in records(base, cursor)[0]):
        assert time.monotonic() < end, "requests are still active a minute after the load"
        time.sleep(0.5)
    time.sleep(1.5)                     # the counters are up to a second old
    return samples, [e["engine"] for e in records(base, cursor)[0]]


def records(base, since):
    entries = []
    while True:
        page = httpx.get(f"{base}/v1/requests", params={"since": since, "limit": 100}, timeout=30).json()
        entries += page["entries"]
        if not page["entries"]:
            return entries, page["next_cursor"]
        since = page["next_cursor"]


def test_without_offloaded_experts_the_target_is_fixed():
    """64 requests, whose KV fits the pool, so that a pause could only come from the control."""
    with serve(MODEL, "--max-running-requests", "64") as base:
        target = control(base)["aimd"]["target"]
        assert target == max(size for size in stats(base)["execution"]["effective"]["cuda_graph"]["batch_sizes"] if size <= runtime(base)["max_running_requests"])
        seen = []
        for early in (False, True, False):              # a full load, one that ends early, and a full one again
            before = replays(base, target)
            leave = (stats(base)["requests"]["engine_output_tokens_total"] or 0) + 600 * target if early else math.inf
            samples, reports = load(base, target, until=lambda sample, leave=leave: (sample["tokens"] or 0) > leave)
            seen += samples
            assert len(reports) == target and not any(r["paused"] for r in reports)
            if not early:
                assert {r["output_tokens"] for r in reports} == {NEW_TOKENS}
                together = replays(base, target) - before
                assert together > 0.9 * NEW_TOKENS, f"only {together} of {NEW_TOKENS} steps had all {target} requests"
        for aimd in [s["aimd"] for s in seen] + [control(base)["aimd"]]:
            assert {k: aimd[k] for k in ("target", *AT_REST)} == {"target": target, **AT_REST}


def test_more_requests_than_the_pool_holds_all_finish():
    with serve(MODEL, "--runtime-cache-gib", "2", "--max-seq-len-override", "8192") as base:
        samples, reports = load(base, 2 * runtime(base)["running_requests_at_context"]["8192"], words=6500)
        assert {r["output_tokens"] for r in reports} == {NEW_TOKENS}
        assert {(s["aimd"]["phase"], s["aimd"]["target"]) for s in samples} == {("fixed", samples[0]["aimd"]["target"])}


def test_with_offloaded_experts_other_sizes_are_tried():
    with serve(FLASH) as base:
        assert stats(base)["execution"]["effective"]["moe_backend"]
        requests, target = runtime(base)["max_running_requests"], control(base)["aimd"]["target"]
        samples, _ = load(base, requests, until=lambda sample: sample["aimd"]["target"] != target)
        assert {s["aimd"]["phase"] for s in samples} <= {"probe", "climb"}
        assert samples[-1]["aimd"]["target"] != target, f"no other size was tried with {requests} requests of {NEW_TOKENS} tokens"


@pytest.mark.parametrize(("variable", "strategy"), [(MODEL, "off"), (MODEL, "learn"), (FLASH, "learn")])
def test_other_strategies_can_be_chosen(variable, strategy):
    with serve(variable, "--concurrency-control", strategy) as base:
        load(base, 4)
        now = control(base)
        if strategy == "off":
            assert "aimd" not in now and "learn" not in now
        else:                                   # it gives way to AIMD when it cannot measure its expert prices
            assert "learn" in now or [s for s in now["switched"] if s["from"] == "learn"], now
