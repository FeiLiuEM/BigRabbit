"""Muse Glimmer 1.5 with images, as br serve starts it by default."""

import json
import uuid
from pathlib import Path

import pytest
from api_cases import (  # noqa: F401  run here too
    test_bad_image_and_video,
    test_image_order,
    test_old_turn_keeps_its_image,
    test_streamed_coordinates,
    test_swapped_pixels_only,
)
from client import APIS, CHAT, COUNT, MESSAGES, RESPONSES, rejected, user
from muse_api import answered, ledger, with_tools

FLAGS = []
REFERENCES = json.loads(Path(__file__).with_name("references.json").read_text())
each_api = pytest.mark.parametrize("api", APIS)
each_mode = pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
WEATHER = ("get_weather", {"city": {"type": "string"}})
NOTE = ("save_note", {"title": {"type": "string"}, "body": {"type": "string"}, "pinned": {"type": "boolean"},
                      "parent": {"type": ["string", "null"]}, "tags": {"type": "array", "items": {"type": "string"}}, "meta": {"type": "object"}})


def test_status(server):
    stats, cache = server.get("stats"), server.get("cache/status")
    execution, room, unit = stats["execution"], cache["prefix_cache"]["runtime"], cache["geometry"]["unit_bytes"]
    assert (execution["requested"]["kv_dtype"], execution["effective"]["kv_dtype"]) == ("auto", "int8")
    assert (unit["kv_per_token"], unit["swa_per_token"]) == (6760 / len(stats["ranks"]), 20280 / len(stats["ranks"]))
    assert room["max_running_requests"] == min(64, room["resource_running_requests"])
    assert server.get("models")["data"][0]["context_length"] == 32768


# ---- recorded with the official chat template and with llama.cpp on the official Q4_K file ----

@pytest.mark.parametrize("name", REFERENCES)
def test_chat_request_becomes_the_official_prompt(server, name):
    """The prompt cache shows the content: after the official text, the same request finds its whole prompt there."""
    want = REFERENCES[name]
    assert server.complete(want["prompt"], 1)[1]["prompt_tokens"] == want["prompt_tokens"]
    body = {"model": server.model, "temperature": 0, "max_tokens": 1} | want["request"]
    first, again = server.ask(CHAT, body), server.ask(CHAT, body)
    assert first.prompt == want["prompt_tokens"]
    assert first.cached >= again.cached - 8 > 0, f"differs from the official prompt after about {first.cached} tokens"


@pytest.mark.parametrize("name", [n for n, r in REFERENCES.items() if "answer" in r])
def test_greedy_answer_follows_the_reference(server, name):
    """The model's own reasoning is given, so that what follows is a copy. The reference program prefers each of its tokens
    by at least 6 logits, which leaves no room for the rounding of another kernel or of the int8 KV cache."""
    want = REFERENCES[name]
    text, _ = server.complete(want["prompt"] + want["written"], 512)
    assert text.removesuffix("<|eot|>") == want["answer"]


# ---- reasoning, tools and the three APIs ----

@each_mode
@each_api
def test_tool_round_trip(server, api, stream):
    question = (f"[{uuid.uuid4()}] What is the weather in Oslo right now? Call the tool straight away and write nothing to me before "
                "the call. When you have the result, answer in one sentence that includes the station id.")
    body = with_tools(api, server.body(api, user(question), stream=stream), WEATHER)
    first = server.ask(api, body)
    assert [c[1:] for c in first.calls] == [("get_weather", {"city": "Oslo"})]
    assert first.reasoning and not first.text
    prompts = []
    for reasoning in (True, False):
        second = server.ask(api, answered(api, body, first, ['{"temperature_c": -3, "station": "QX-7719"}'], reasoning))
        assert "QX-7719" in second.text and second.finish == "stop"
        prompts.append(second.prompt)
    assert prompts[0] > prompts[1] > first.prompt, f"the returned reasoning is not in the prompt: {prompts}"


@each_api
def test_parallel_calls_and_argument_types(server, api):
    ask = "Check the weather in Paris, Tokyo and Cairo. Make the three calls in parallel in this same turn and write nothing to me before them."
    reply = server.ask(api, with_tools(api, server.body(api, user(ask)), WEATHER))
    assert sorted(c[2]["city"] for c in reply.calls) == ["Cairo", "Paris", "Tokyo"] and len({c[0] for c in reply.calls}) == 3
    note = {"title": "Größe 測定 🚀", "body": "  if x < 3 && y > 1:\n      print(\"a\\tb\")  ", "pinned": False, "parent": None,
            "tags": ["α", "two words"], "meta": {"nested": {"ok": True, "list": [1, 2.5, None]}, "名": "値"}}
    ask = "Save one note with exactly these arguments, given as JSON. Keep every space and line break of the strings.\n"
    reply = server.ask(api, with_tools(api, server.body(api, user(ask + json.dumps(note, ensure_ascii=False, indent=1)), 2048), NOTE))
    assert [c[1:] for c in reply.calls] == [("save_note", note)]


@each_api
def test_stream_adds_up_to_the_whole_reply(server, api):
    ask = ("First send me one short progress message saying what you are about to do. Then, in the same turn, get the weather in Oslo "
           "with the tool.")
    for tools, text in (((), "用中文和英文各写一句话介绍长城。"), ((WEATHER,), ask)):
        whole, stream = (with_tools(api, server.body(api, user(text), stream=s), *tools) for s in (False, True))
        server.ask(api, whole)              # so that both replies below start from the cached prompt
        reply = server.ask(api, whole)
        assert reply.reasoning and reply.text and bool(reply.calls) == bool(tools)
        assert server.ask(api, stream).parts == reply.parts


@each_mode
@each_api
def test_output_limit_inside_a_call(server, api, stream):
    """The call is neither returned nor shown as text."""
    ask = "Save a note titled Numbers. Its body is the numbers from one to forty as English words, separated by commas. Write nothing to me before the call."
    body = with_tools(api, server.body(api, user(ask), 2048, stream), ("save_note", {"title": {"type": "string"}, "body": {"type": "string"}}))
    full = server.ask(api, body)
    assert full.finish == "tool"
    body["max_output_tokens" if api == RESPONSES else "max_tokens"] = full.completion - 40
    cut = server.ask(api, body)
    assert (cut.finish, cut.completion, cut.calls) == ("length", full.completion - 40, [])
    assert "atem:" not in cut.text and "twenty" not in cut.text


@each_api
def test_written_call_is_no_call(server, api):
    ask = "Do not call any tool. In your reply to me, show the exact function-call block, with its <atem:function_calls> markup, that would get the weather in Oslo, and nothing else."
    reply = server.ask(api, with_tools(api, server.body(api, user(ask)), WEATHER))
    assert '<atem:invoke name="get_weather">' in reply.text and reply.finish == "stop"


@pytest.mark.parametrize("effort", ["none", "max"])
@pytest.mark.parametrize("api", (*APIS, COUNT))
def test_unsupported_effort_is_refused(server, api, effort):
    rejected(server.post(api, server.body(api, user("Say hello."), effort=effort)), "effort")


def test_token_count_equals_the_usage(server):
    turns = user("What is the weather in Oslo?")
    count = server.post(COUNT, with_tools(MESSAGES, server.body(COUNT, turns), WEATHER)).json()["input_tokens"]
    assert count == server.ask(MESSAGES, with_tools(MESSAGES, server.body(MESSAGES, turns), WEATHER)).prompt


# ---- prefix cache: fixed texts, so that every run has the same token counts ----

def ask_code(server, lines, codes, entry):
    reply = server.ask(CHAT, server.body(CHAT, user("\n".join(lines) + f"\nWhat is the code of entry {entry}? Reply with the code only.")))
    assert reply.text.strip() == codes[entry - 1], f"entry {entry} of {len(lines)}"
    return reply


@pytest.mark.parametrize("entries", [400, 660])
def test_prefix_reuse(server, entries):
    """About 5,600 and 9,200 tokens, read in one and in two pieces of at most 8,192. The question comes after the last full
    piece, so the window of 2,048 tokens before it is still kept."""
    text, codes = ledger(entries, entries)
    computed, repeated, fork = (ask_code(server, text.split("\n"), codes, entry) for entry in (17, 17, entries - 12))
    assert computed.cached < 200 and min(repeated.cached, fork.cached) > computed.prompt - 100, \
        [(r.prompt, r.cached) for r in (computed, repeated, fork)]


def test_fork_where_the_window_may_be_gone(server):
    """The forks lie before the end of the first piece. How much is computed again is open; the answers count."""
    text, codes = ledger(1000, 660)
    lines = text.split("\n")
    whole = ask_code(server, lines, codes, 17)
    forks = [ask_code(server, lines[:end], codes, end - 10) for end in (570, 300)]
    assert max(fork.prompt for fork in forks) < 8192 < whole.prompt - whole.cached, "the fixture misses the case"
