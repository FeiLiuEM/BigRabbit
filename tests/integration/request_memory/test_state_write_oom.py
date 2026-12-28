"""Set BIGRABBIT_URL and BIGRABBIT_OOM_FLAG for an idle server with a drafter and captured graphs using fixture/sitecustomize.py."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import httpx
import pytest

from decode_oom import check_interruption, chunk
from test_oom_recovery import check_success, get, idle, instance, payload, stream_events


def count(model, path, last):
    body = payload(model, path, False)
    text = f"Count from 1 to {last}, separated by commas. Do not skip any numbers."
    if path == "responses":
        return dict(body, input=text, max_output_tokens=4096)
    return dict(body, messages=[dict(role="user", content=text)], max_tokens=4096)


def read(client, path, body, writing):
    events, chunks = [], 0
    with client.stream("POST", "/v1/" + path, json=dict(body, stream=True)) as response:
        for event in stream_events(response):
            events.append(event)
            chunks += chunk(event)
            if chunk(event) and chunks == 5:
                writing.wait(60)
    return events


def complete(events, path):
    if path == "responses":
        return events[-1]["type"] in ("response.completed", "response.incomplete")
    if path == "messages":
        return events[-1]["type"] == "message_stop"
    return any(c.get("finish_reason") in ("length", "stop") for e in events for c in e.get("choices", []))


def test_state_write_oom():
    url, trigger = os.getenv("BIGRABBIT_URL"), os.getenv("BIGRABBIT_OOM_FLAG")
    if not url or not trigger:
        pytest.skip("set BIGRABBIT_URL and BIGRABBIT_OOM_FLAG for an isolated fault-injection server")
    flag = Path(trigger)
    with httpx.Client(base_url=url, timeout=600) as client, ThreadPoolExecutor(6) as pool:
        server = instance(client)
        model = get(client, "/v1/models")["data"][0]["id"]
        idle(client)
        # Captured graphs write without allocating, so the failure waits for a stream to end.
        # The streams end by themselves. One that stops at its output limit does not reproduce it.
        requests = [(path, count(model, path, last)) for last in (50, 150)
                    for path in ("chat/completions", "responses", "messages")]
        writing = Barrier(len(requests) + 1)
        streams = [pool.submit(read, client, path, body, writing) for path, body in requests]
        writing.wait(60)
        try:
            with flag.open("x") as marker:
                marker.write("0 1")
            results = [stream.result() for stream in streams]
            assert not flag.exists(), "injection was not consumed"
        finally:
            flag.unlink(missing_ok=True)
        # The failure may also meet the batch itself, which then ends with errors.
        for (path, _), events in zip(requests, results):
            if not complete(events, path):
                check_interruption(events, path)
        idle(client)
        assert instance(client) == server
        retries = [pool.submit(client.post, "/v1/" + path, json=body) for path, body in requests]
        for (path, _), retry in zip(requests, retries):
            check_success(retry.result(), path, False)
        idle(client)
        assert instance(client) == server
