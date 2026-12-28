import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from urllib.request import Request, urlopen

import pytest


def test_concurrent_isolation():
    url = os.getenv("BR_ISOLATION_URL")
    if not url:
        pytest.skip("Set BR_ISOLATION_URL to a Qwen4 server with MTP enabled")

    def api(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = Request(url.rstrip("/") + path, data, {"Content-Type": "application/json"})
        with urlopen(req, timeout=300) as response:
            return json.load(response)

    assert api("/health")["status"] == "ok"
    before = api("/v1/stats")
    assert before["speculative"]["drafter"] == "mtp"
    codes = [f"ORBIT-{n // 1000}-PINE-{n % 1000:03d}"
             for n in random.sample(range(100_000_000, 1_000_000_000), 36)]
    record_id = re.compile(r"(?<![\w-])ORBIT-\d+-PINE-\d+(?![\w-])")
    gate = Barrier(12)

    def echo(i):
        rng = random.Random(codes[i])
        log = "".join(f"On day {day}, {rng.randrange(100)} visitors arrived by train and "
                      f"{rng.randrange(100)} arrived by bus.\n" for day in range(120 if i % 2 else 1))
        prompt = ("Read the following record. Return only the Record ID value from the last line.\n"
                  f"{log}Record ID: {codes[i]}")
        gate.wait()
        reply = api("/v1/chat/completions", {
            "model": before["model"]["id"], "temperature": 0, "reasoning_effort": "off",
            "max_tokens": 96, "messages": [{"role": "user", "content": prompt}],
        })
        return codes[i], reply["choices"][0]

    errors = []
    exact = 0
    repeated = 0
    with ThreadPoolExecutor(12) as pool:
        for start in range(0, len(codes), 12):
            for code, choice in pool.map(echo, range(start, start + 12)):
                message = choice["message"]
                text = (message.get("content") or "").strip()
                reasoning = message.get("reasoning_content") or ""
                exact += text == code
                other = {c for c in codes if c != code and (c in text or c in reasoning)}
                other.update(c for c in record_id.findall(reasoning) if c != code)
                if other:
                    errors.append((code, "foreign code", other))
                matches = record_id.findall(text)
                repeated += matches.count(code) > 1
                if set(matches) != {code}:
                    errors.append((code, "expected only the matching Record ID", text))
                if choice["finish_reason"] != "stop":
                    errors.append((code, "unexpected finish", choice["finish_reason"]))
    print(f"{exact}/{len(codes)} replies contained only the expected Record ID")
    print(f"{repeated}/{len(codes)} replies repeated their own Record ID")
    assert api("/health")["status"] == "ok"
    after = api("/v1/stats")
    assert after["instance_id"] == before["instance_id"]
    assert after["speculative"]["draft_tokens"] > before["speculative"]["draft_tokens"]
    assert not errors, errors
