"""Run against an idle server with a one-shot allocation failure injector."""

import asyncio
import json
import os
from pathlib import Path
from uuid import uuid4

import httpx
import pytest


URL = os.getenv("BIGRABBIT_URL")
FLAG = os.getenv("BIGRABBIT_OOM_FLAG")
TOKENS = 768

pytestmark = pytest.mark.skipif(
    not (URL and FLAG), reason="requires BIGRABBIT_URL and BIGRABBIT_OOM_FLAG"
)


def _chat(model, prompt, tokens):
    return {
        "model": model,
        "messages": [{"role": "user", "content": f"{uuid4().hex}\n{prompt}"}],
        "max_tokens": tokens,
        "temperature": 0,
        "ignore_eos": True,
    }


async def _get(client, path):
    return (await client.get(path)).raise_for_status().json()


async def _runtime(client):
    return (await _get(client, "/v1/cache/status"))["prefix_cache"]["runtime"]


async def _stream(client, body, pieces):
    body = dict(body, stream=True, stream_options={"include_usage": True})
    request_id = finish = usage = None
    done = False
    async with client.stream("POST", "/v1/chat/completions", json=body) as response:
        assert response.status_code == 200, await response.aread()
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            assert not done
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                continue
            event = json.loads(data)
            assert "error" not in event, event
            request_id = request_id or event["id"]
            assert event["id"] == request_id
            if event["choices"]:
                assert finish is None
                choice, = event["choices"]
                delta = choice["delta"]
                text = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                if text:
                    pieces.append(text)
                finish = choice.get("finish_reason")
            if event.get("usage"):
                assert usage is None and finish == "length"
                usage = event["usage"]
    assert done and finish == "length"
    assert usage and usage["completion_tokens"] == TOKENS
    assert usage["total_tokens"] == usage["prompt_tokens"] + TOKENS


async def _fail_prefill(client, model, count):
    flag = Path(FLAG)
    assert flag.is_absolute() and not flag.exists()
    before = (await _get(client, "/v1/stats"))["scheduling"]["prefetch_attempts"]
    requeued = (await _runtime(client)).get("oom_requeued", 0)
    body = _chat(model, " hello" * 32768, 8)
    flag.write_text("128 64\n")
    try:
        request = asyncio.create_task(client.post("/v1/chat/completions", json=body))
        observed = False
        while True:
            stats = (await _get(client, "/v1/stats"))["scheduling"]
            wave = stats.get("last_wave") or {}
            if wave.get("rows", 0) >= 1024 and wave["riders"] == count:
                observed = True
            if request.done():
                break
            await asyncio.sleep(0.1)
        response = await request
        assert response.status_code == 503, response.text[:500]
        assert response.json()["error"]["code"] == "inference_memory_exhausted"
        assert not flag.exists()
        assert observed and stats["prefetch_attempts"] > before, (
            wave, before, stats["prefetch_attempts"]
        )
        return requeued + count
    finally:
        flag.unlink(missing_ok=True)


async def _run(count):
    async with httpx.AsyncClient(base_url=URL, timeout=300) as client:
        model = (await _get(client, "/v1/models"))["data"][0]["id"]
        instance = (await _get(client, "/health"))["instance_id"]
        failed = (await _get(client, "/v1/stats"))["requests"]["failed"]
        pieces = [[] for _ in range(count)]
        prompt = "Write the word hello 5000 times separated by spaces. " \
                 "Start immediately. No other text."
        streams = [
            asyncio.create_task(_stream(client, _chat(model, prompt, TOKENS), p))
            for p in pieces
        ]
        while min(map(len, pieces)) < 5:
            for task in streams:
                if task.done():
                    await task
                    pytest.fail("a stream finished before injection")
            await asyncio.sleep(0.05)
        expected = await _fail_prefill(client, model, count)
        offsets = list(map(len, pieces))
        await asyncio.gather(*streams)
        assert (await _runtime(client))["oom_requeued"] == expected
        for p, offset in zip(pieces, offsets):
            assert len(p) > offset
        reply = await client.post("/v1/chat/completions", json=_chat(model, "Hi", 8))
        assert reply.raise_for_status().json()["usage"]["completion_tokens"] == 8
        health = await _get(client, "/health")
        assert health["status"] == "ok" and health["instance_id"] == instance
        for _ in range(50):
            requests = (await _get(client, "/v1/stats"))["requests"]
            runtime = await _runtime(client)
            if (requests["active"] == requests["queued"] == 0
                    and runtime["prefill_claims"] == runtime["prefill_returns"]
                    and runtime["prefill_borrowed_bytes"] == runtime["prefill_claimed_bytes"] == 0):
                break
            await asyncio.sleep(0.1)
        else:
            pytest.fail(f"server did not return to idle: {requests}, {runtime}")
        assert requests["failed"] == failed + 1


@pytest.mark.parametrize("count", [1, 3])
def test_rider_stream_survives_prefill_oom(count):
    asyncio.run(_run(count))
