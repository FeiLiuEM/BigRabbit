import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import pytest


def test_glimmer_auto_capacity():
    model = os.getenv("BR_MUSE_MODEL")
    gpu = os.getenv("CUDA_VISIBLE_DEVICES")
    if os.getenv("CI") or not model or not gpu or gpu == "-1" or "," in gpu:
        pytest.skip("Set BR_MUSE_MODEL to a local Q4_K GGUF and select one GPU")
    assert Path(model).is_file()
    with socket.socket() as api, socket.socket() as engine:
        api.bind(("127.0.0.1", 0))
        port = api.getsockname()[1]
        engine.bind(("127.0.0.1", port + 1))

    def get_json(path, body=None):
        req = Request(f"http://127.0.0.1:{port}{path}", headers={"Content-Type": "application/json"})
        with urlopen(req, None if body is None else json.dumps(body).encode(), timeout=60) as response:
            return json.load(response)

    name = f"glimmer-capacity-{port}"
    command = [
        sys.executable, "-m", "bigrabbit.cli", "serve", "--model-path", model,
        "--host", "127.0.0.1", "--port", str(port), "--safety-config", "off",
        "--served-model-name", name, "--text-model-only", "--speculative-method", "none",
        "--kv-dtype", "int8", "--memory-ratio", "0.98", "--max-seq-len-override", "32768",
    ]
    with subprocess.Popen(command, start_new_session=True) as server:
        try:
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                assert server.poll() is None, "br serve exited before readiness"
                try:
                    health = get_json("/health")
                    assert health["status"] != "error", health
                    if health["status"] == "ok":
                        break
                except URLError:
                    pass
                time.sleep(1)
            else:
                pytest.fail("br serve did not become ready")
            served = get_json("/v1/models")["data"][0]
            assert served["id"] == name
            assert served["context_length"] == 32768
            for prompt in ("Say hello.", "Say goodbye."):
                reply = get_json("/v1/chat/completions", {
                    "model": served["id"], "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0, "max_tokens": 64,
                })
                assert reply["usage"]["completion_tokens"] > 0
                assert reply["choices"][0]["message"]["content"]
            assert get_json("/v1/cache/status")["prefix_cache"]["runtime"]["prefill_tile_tokens"] > 1
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
