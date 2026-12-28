"""Muse Glimmer 1.5 without images, with 6 of the 78 groups of every feed-forward layer in host memory: 3 are copied to
the GPU in each step and 3 are computed by the CPU. Long prompts copy all 6."""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
from client import APIS, CHAT, user
from muse_api import free_port, ledger

FLAGS = ["--text-model-only", "--dense-split", "3+3"]
REFUSED = {
    "15": "expected auto or COPY+CPU, for example 5+10, got '15'",
    "78+0": "--dense-split 78+0: a feed-forward has 78 groups and at least one stays on the GPU",
}


def test_refused_at_start():
    model = os.environ.get("BR_MUSE_MODEL") or pytest.skip("BR_MUSE_MODEL names no model")

    def refused(options):
        command = ["timeout", "120", sys.executable, "-m", "bigrabbit.cli", "serve", "--model", model, "--port", str(free_port()),
                   "--safety-config", "off", "--dense-split", *options.split()]
        done = subprocess.run(command, capture_output=True, text=True, check=False)
        output = " ".join((done.stdout + done.stderr).split())
        assert done.returncode and REFUSED[options] in output, f"{options}: {output[-1500:]}"

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(refused, REFUSED))


def test_status(server):
    split = server.get("stats")["execution"]["resources"]["dense_split"]
    assert [split[key] for key in ("groups", "copy", "cpu", "short_bytes")] == [78, 3, 3, 0]
    assert split["copy_rows"] >= 1 and split["host_bytes"] > 0 and split["speeds"]


@pytest.mark.parametrize("at_once", [1, 8])
def test_answers(server, at_once):
    def one(k):
        text, codes = ledger(k, 40)
        question = f"{text}\nWrite the codes of entries 11 to 30 in this order, one per line, and nothing else."
        reply = server.ask(APIS[k % 3], server.body(APIS[k % 3], user(question), stream=k % 2 == 0))
        assert reply.text.split() == codes[10:30], f"request {k}"

    with ThreadPoolExecutor(at_once) as pool:
        list(pool.map(one, range(at_once, 2 * at_once)))


def test_long_prompt(server):
    """The entry lies far outside the window of 2,048 tokens."""
    text, codes = ledger(100, 2000)
    reply = server.ask(CHAT, server.body(CHAT, user(f"{text}\nWhat is the code of entry 700? Reply with the code only.")))
    assert reply.prompt > 25000 and reply.text.strip() == codes[699]
