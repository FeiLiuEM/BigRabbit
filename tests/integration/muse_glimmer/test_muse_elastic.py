"""Muse Glimmer 1.5 on a card that holds all weights and short requests, but not the KV cache of a long prompt. Part of the
feed-forward weights leaves for host memory while the long request runs, and returns afterwards."""

import time
from concurrent.futures import ThreadPoolExecutor

from client import CHAT, user
from muse_api import ledger

# Of an empty 24 GiB card the server may use so much that about 0.5 GiB is left beside the weights.
FLAGS = ["--text-model-only", "--max-seq-len-override", "131072", "--memory-ratio", "0.64", "--kv-dtype", "bf16"]


def layers_away(server):
    runtime = server.get("cache/status")["prefix_cache"]["runtime"]
    return runtime["weight_layers"] - runtime["weight_lent_layers"]


def copy_codes(server, seed, entries, first):
    text, codes = ledger(seed, entries)
    question = f"{text}\nWrite the codes of entries {first} to {first + 19} in this order, one per line, and nothing else."
    reply = server.ask(CHAT, server.body(CHAT, user(question), stream=True))
    assert reply.text.split() == codes[first - 1:first + 19]
    return reply


def test_weights_leave_for_a_long_prompt_and_return(server):
    copy_codes(server, 1, 40, 11)
    assert layers_away(server) == 0
    away = 0
    with ThreadPoolExecutor(1) as pool:
        long = pool.submit(copy_codes, server, 2, 3600, 1500)
        while not long.done():
            away = max(away, layers_away(server))
            copy_codes(server, 3, 40, 11)
        assert long.result().prompt > 45000
    assert away > 0, "the prompt pushed no weights out"
    end = time.monotonic() + 15
    while layers_away(server) and time.monotonic() < end:
        time.sleep(0.2)
    assert layers_away(server) == 0
    copy_codes(server, 1, 40, 11)
