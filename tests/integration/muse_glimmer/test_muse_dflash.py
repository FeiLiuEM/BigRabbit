"""Muse Glimmer 1.5 with a DFlash2 draft, as br serve starts it by default. Rounds have other lengths in each run, so greedy
text may differ at near ties: the tests ask for texts that have only one right form."""

import os
import time
from concurrent.futures import ThreadPoolExecutor

import api_cases
import pytest
import test_muse_dense_split as undrafted
import test_muse_server as muse
from client import CHAT, RESPONSES, user
from muse_api import count_lines, ledger

pytest.importorskip("flashinfer", reason="DFlash2 needs FlashInfer in the Python environment that runs the tests")
DRAFT = os.environ.get("BR_MUSE_DRAFT", "")
DFLASH = ["--speculative-method", "dflash", "--speculative-draft-model-path", DRAFT]
FLAGS, NEEDS, ENV = DFLASH, ["BR_MUSE_DRAFT"], {"BIGRABBIT_EXPERIMENTAL": "1"}


def look_up(server, text, codes, entry):
    """The entry whose code the model names."""
    question = f"\nWhat is the code of entry {entry}? Reply with the code only."
    return codes.index(server.ask(CHAT, server.body(CHAT, user(text + question))).text.strip()) + 1


def count(server, code, lines, **options):
    """A text that is easy to guess."""
    return server.ask(CHAT, server.body(CHAT, count_lines(code, lines), lines * 12 + 512) | options).text.strip().split("\n")


def test_several_long_prompts(server):
    """8,400 tokens each, as the first load after the start, when the largest buffers are needed for the first time. The model
    itself names the neighbouring line now and then."""
    text, codes = ledger(7, 600)
    asked = range(35, 435, 50)
    with ThreadPoolExecutor(8) as pool:
        named = list(pool.map(lambda entry: look_up(server, text, codes, entry), asked))
    assert sum(n != e for n, e in zip(named, asked)) <= 1 and all(abs(n - e) <= 1 for n, e in zip(named, asked)), named


def test_one_long_prompt(server):
    """30,000 tokens: an entry far outside the window of 2,048, then with the cached prompt one near the end."""
    text, codes = ledger(8, 2100)
    assert [look_up(server, text, codes, entry) for entry in (100, 2080)] == [100, 2080]


def test_status(server, request):
    stats, dflash = server.get("stats"), server.get("cache/status")["geometry"]["dflash"]
    speculative, effective = stats["speculative"], stats["execution"]["effective"]
    control = "fixed" if "fixed" in request.module.FLAGS else "adaptive"
    assert speculative["enabled"] and speculative["drafter"] == effective["drafter"] == "dflash2"
    assert speculative["max_draft_steps"] == effective["speculative_num_steps"] == 15
    assert speculative["dflash_control"] == control and ("dflash_executed_nominal" in speculative) == (control == "adaptive")
    assert speculative["dflash_dense_quant"] == dflash["dense_quant"] == "gguf"
    assert dflash["active"] and dflash["weight_bytes"] > 0


def counters(server):
    """They reach the status about once a second."""
    while server.get("stats")["requests"]["active"]:
        time.sleep(0.2)
    time.sleep(1.5)
    stats = server.get("stats")
    return stats["speculative"], stats["cuda_graph"]["speculative_eager"]


@pytest.mark.parametrize("requests", [1, 4, 12])
def test_drafts_are_used(server, requests):
    """Every round runs in a CUDA graph, and most guesses of this text are right. With fixed control every round drafts: at most
    8 for each request in a round of more than 8 requests, else 15; the rounds at the beginning and the end have fewer requests.
    Adaptive control may decode several requests without drafts when that is cheaper."""
    assert requests <= 8 or server.get("cache/status")["prefix_cache"]["runtime"]["max_running_requests"] > 8
    before, eager = counters(server)
    with ThreadPoolExecutor(requests) as pool:
        texts = list(pool.map(lambda k: count(server, f"amber-delta-{300 + k}", 60), range(requests)))
    after, eager_after = counters(server)
    assert texts == [[f"{i} amber-delta-{300 + k}" for i in range(1, 61)] for k in range(requests)]
    lengths = [b - a for a, b in zip(before["draft_length_histogram"], after["draft_length_histogram"], strict=True)]
    drafts, accepted = (after[k] - before[k] for k in ("draft_tokens", "accepted_draft_tokens"))
    assert accepted <= drafts == sum(n * rounds for n, rounds in enumerate(lengths)), (drafts, accepted, lengths)
    assert eager_after == eager
    fixed = after["dflash_control"] == "fixed"
    if fixed or requests == 1:
        assert accepted > drafts / 2, (drafts, accepted, lengths)
    if fixed:
        assert sum(lengths[1:9]) > sum(lengths[9:]) if requests > 8 else lengths[15] > sum(lengths) / 2, lengths


@pytest.mark.parametrize("at_once", [1, 8])
def test_answers_as_without_a_draft(server, at_once):
    """The case that the servers with a dense split pass without a draft. 8 requests use all three APIs, whole and streamed.
    Only fixed control has to draft here."""
    before, _ = counters(server)
    undrafted.test_answers(server, at_once)
    after, _ = counters(server)
    assert after["dflash_control"] == "adaptive" or after["draft_tokens"] > before["draft_tokens"]


def test_output_limit_is_exact(server):
    """A round writes up to 16 tokens, but never past max_tokens."""
    for limit in (1, 2, 15, 16, 17, 18, 33):
        assert server.complete("one two three four five " * 40, limit)[1]["completion_tokens"] == limit


def test_stop_string_inside_a_round(server):
    for line in (5, 17, 30):
        assert count(server, "basil-hazel-555", 40, stop=[f"{line} basil"]) == [f"{i} basil-hazel-555" for i in range(1, line)]


def test_greedy_answers_follow_the_reference(server):
    """No near ties here: the reference program prefers each token by at least 6 logits."""
    for name in [n for n, r in muse.REFERENCES.items() if "answer" in r]:
        muse.test_greedy_answer_follows_the_reference(server, name)


def test_streamed_tool_call_and_its_result(server):
    muse.test_tool_round_trip(server, RESPONSES, stream=True)


def test_pictures(server):
    api_cases.test_image_order(server, CHAT)
