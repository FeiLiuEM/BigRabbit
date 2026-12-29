r"""Check a ready, dedicated Qwen4-35B-A3B UD-Q4_K_XL server on one RTX 4090.

Use each of 8, 10.75 and 10.8 GiB with both group sizes 2 and 20. Restart the
server for each pair, keeping the defaults for context and speculative decoding.
For example, with MODEL pointing to the first GGUF shard, run in one terminal

    br serve --model "$MODEL" --prefix-cache-host-gib 10.75 \
        --prefill-layer-group-size 20 >serve.log 2>&1

Once ready, run in a second terminal

    python tests/integration/test_startup_capacity.py http://127.0.0.1:1919 10.75 20 serve.log

After restarting with 10.8 GiB and group size 2, check the new server with pytest

    BR_STARTUP_CASE="http://127.0.0.1:1919 10.8 2 serve.log" \
        pytest tests/integration/test_startup_capacity.py

For the explicit control, add --max-seq-len-override 32768 --max-running-requests 1
--speculative-method none --cuda-graph-max-bs 0 to the server and --disabled to the test.
"""

import argparse
import json
import os
import re
import shlex
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen


def verify(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("url")
    parser.add_argument("host_gib", type=float)
    parser.add_argument("group", type=int)
    parser.add_argument("log", type=Path)
    parser.add_argument("--disabled", action="store_true")
    args = parser.parse_args(argv)

    def api(path, body=None):
        data = json.dumps(body).encode() if body else None
        request = Request(args.url.rstrip("/") + path, data, {"Content-Type": "application/json"})
        with urlopen(request, timeout=120) as response:
            return json.load(response)

    assert api("/health")["status"] == "ok"
    model = api("/v1/models")["data"][0]
    ctx = 32768 if args.disabled else 1048576
    assert model["context_length"] == model["max_model_len"] == ctx, model

    def complete(start):
        reply = api(
            "/v1/completions",
            {
                "model": model["id"],
                "prompt": f"Count up to 100: {start}, {start + 1}, {start + 2},",
                "max_tokens": 32,
                "temperature": 0,
            },
        )
        choice = reply["choices"][0]
        assert choice["finish_reason"] in ("stop", "length"), reply
        assert any(c.isalnum() for c in choice["text"]), reply
        assert 0 < reply["usage"]["completion_tokens"] <= 32, reply
        return reply["id"]

    if args.disabled:
        with ThreadPoolExecutor(2) as pool:
            ids = list(pool.map(complete, [1, 11]))
        records = {r["id"]: r for r in api("/v1/requests")["entries"]}
        for key in ids:
            engine = records[key]["engine"]
            assert engine["target"] == 1, engine
            assert engine["graph_steps"] == engine["draft_tokens"] == 0, engine
            assert engine["eager_steps"] > 0, engine
    else:
        complete(1)

    stats = api("/v1/stats")
    (gpu,) = stats["gpus"]
    assert "4090" in gpu["name"], gpu
    assert stats["model"]["ctx"] == ctx, stats["model"]
    host = stats["shared_pool"]["host_budget_bytes"]
    assert host == int(args.host_gib * 2**30), host
    effective = stats["execution"]["effective"]
    assert effective["dense_quant"] == "gguf", effective
    assert effective["kv_placement"] == "kv-hybrid", effective
    assert effective["batching_policy"] == "wave", effective
    spec = stats["speculative"]
    drafter = spec["drafter"] if spec["enabled"] else "off"
    if args.disabled:
        assert not spec["enabled"] and not stats["cuda_graph"]["enabled"]
    else:
        assert stats["execution"]["requested"]["speculative_method"] is None
        assert spec["enabled"] and drafter == "dflash2", drafter
        assert spec["dflash_control"] == "adaptive", spec["dflash_control"]
        assert effective["speculative_max_requests"] is None, effective

    groups = re.findall(
        r"requested_group_size=(\d+), effective_group_size=(\d+)", args.log.read_text()
    )
    assert groups, "Missing resident wave expert cache log"
    requested, actual = map(int, groups[-1])
    assert requested == args.group and 0 < actual <= requested, groups[-1]
    print(
        f"ctx={ctx} host={args.host_gib:g} GiB group={requested}->{actual} "
        f"drafter={drafter}"
    )


def test_startup_capacity():
    import pytest

    if not (case := os.getenv("BR_STARTUP_CASE")):
        pytest.skip("Set BR_STARTUP_CASE for a running Qwen4 server")
    verify(shlex.split(case))


if __name__ == "__main__":
    verify()
