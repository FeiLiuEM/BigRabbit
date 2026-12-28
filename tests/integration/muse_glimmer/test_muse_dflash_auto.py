"""Public DFlash selection for a single GPU with local Glimmer 1.5 GGUF files."""

import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

import pytest
import requests
from muse_api import need


def test_public_dflash_options(monkeypatch):
    monkeypatch.delenv("BIGRABBIT_EXPERIMENTAL", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    help_text = subprocess.check_output([sys.executable, "-m", "bigrabbit.cli", "serve", "--help"], text=True)
    match = re.search(r"--speculative-method\s+\{([^}]+)\}", help_text)
    assert match
    methods = set(match[1].split(","))
    assert {"mtp", "none", "dflash"} <= methods
    assert "self" not in methods
    assert "--speculative-draft-model-path" in help_text.split()


def wait_for_stats(server, url, log):
    deadline = time.monotonic() + 300
    while server.poll() is None and time.monotonic() < deadline:
        try:
            response = requests.get(url.removesuffix("/v1") + "/health", timeout=2)
            if response.ok:
                health = response.json()
                if health["status"] == "ok" and health["maintenance"] == "serving":
                    return requests.get(url + "/stats", timeout=10).json()["speculative"]
        except requests.ConnectionError:
            pass
        time.sleep(1)
    pytest.fail(log.read_text()[-2000:])


@pytest.mark.parametrize("case", ["sibling", "offline", "none", "zero", "explicit"])
def test_dflash_selection(case, tmp_path, monkeypatch):
    need("BR_MUSE_MODEL", "BR_MUSE_DRAFT")
    model = Path(os.environ["BR_MUSE_MODEL"]).absolute()
    draft = Path(os.environ["BR_MUSE_DRAFT"]).absolute()
    target = tmp_path / model.name
    target.symlink_to(model)
    if case not in ("offline", "explicit"):
        (tmp_path / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf").symlink_to(draft)

    monkeypatch.delenv("BIGRABBIT_EXPERIMENTAL", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf/hub"))
    flags = {
        "none": ["--speculative-method", "none"],
        "zero": ["--speculative-num-steps", "0"],
        "explicit": ["--speculative-method", "dflash", "--speculative-draft-model-path", str(draft)],
    }
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/v1"
    command = [
        sys.executable, "-m", "bigrabbit.cli", "serve", "--model", str(target),
        "--host", "127.0.0.1", "--port", str(port), "--text-model-only", "--safety-config", "off",
        "--max-seq-len-override", "16384", *flags.get(case, []),
    ]
    log = tmp_path / "server.log"
    with log.open("w") as output, subprocess.Popen(
        command, stdout=output, stderr=subprocess.STDOUT, start_new_session=True
    ) as server:
        try:
            before = wait_for_stats(server, url, log)
            model_id = requests.get(url + "/models", timeout=10).json()["data"][0]["id"]
            reply = requests.post(url + "/chat/completions", json={
                "model": model_id, "messages": [{"role": "user", "content": "Count from 1 to 100."}],
                "temperature": 0, "max_tokens": 48,
            }, timeout=120)
            assert reply.ok and reply.json()["usage"]["completion_tokens"] > 1, reply.text
            after = requests.get(url + "/stats", timeout=10).json()["speculative"]
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)

    if case in ("sibling", "explicit"):
        assert after["enabled"] and after["drafter"] == "dflash2", after
        assert after["draft_tokens"] > before["draft_tokens"], (before, after)
    else:
        assert not after["enabled"], after
        assert after.get("draft_tokens", 0) == before.get("draft_tokens", 0), (before, after)
    if case == "offline":
        text = log.read_text()
        assert "DFlash2" in text and "continuing without speculative decoding" in text, text[-2000:]
