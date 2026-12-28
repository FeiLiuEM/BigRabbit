"""The three structured APIs with tools and reasoning, on top of the client of the static image tests."""

import json
import os
import random
import shlex
import socket
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import requests
import torch
from client import CHAT, MESSAGES, RESPONSES, Client, events, user

MESSAGE_LIST = {CHAT: "messages", RESPONSES: "input", MESSAGES: "messages"}
FINISH = {"stop": "stop", "end_turn": "stop", "tool_calls": "tool", "tool_use": "tool", "length": "length", "max_tokens": "length",
          "incomplete": "length"}


def need(*variables):
    """Skips the test unless each variable names a local file or folder and a card is visible."""
    for variable in variables:
        path = os.environ.get(variable)
        if not path or not Path(path).exists():
            pytest.skip(f"{variable} names no model" if not path else f"{variable}: {path} does not exist")
    if not torch.cuda.device_count():
        pytest.skip("no NVIDIA card is visible")


def free_port():
    """The server takes the next port too, but only after it has loaded for a while. Both lie below the range from which the system
    gives ports to clients, so no connection takes the second one meanwhile."""
    while True:
        port = random.randrange(20000, 32000)
        with socket.socket() as first, socket.socket() as second:
            try:
                first.bind(("", port))
                second.bind(("", port + 1))
            except OSError:
                continue
            return port


def serve(flags):
    """(URL, command) of a server on a free port."""
    port = free_port()
    return f"http://127.0.0.1:{port}", [
        sys.executable, "-m", "bigrabbit.cli", "serve", "--model", os.environ["BR_MUSE_MODEL"], "--port", str(port), "--safety-config", "off",
        "--max-seq-len-override", "32768", *flags, *shlex.split(os.environ.get("BR_MUSE_ARGS", ""))]


@dataclass
class Reply:
    reasoning: str
    text: str
    calls: list         # (id, name, arguments)
    finish: str         # stop, tool or length
    prompt: int
    cached: int
    completion: int
    turn: list          # what the client sends back as the assistant's turn

    @property
    def parts(self):
        """What two replies to the same request must share; call ids differ."""
        return self.reasoning, self.text, [c[1:] for c in self.calls], self.finish, self.prompt, self.completion


class Server(Client):
    def body(self, api, turns, budget=1024, stream=False, effort="low"):
        """Reasoning comes before every answer and counts as output, so the budget has room for it."""
        body = super().body(api, turns, max(budget, 1024), stream)
        body |= {"reasoning_effort": effort} if api == CHAT else {"reasoning": {"effort": effort}} if api == RESPONSES \
            else {"output_config": {"effort": effort}}
        if api == CHAT and stream:
            body["stream_options"] = {"include_usage": True}
        return body

    def ask(self, api, body):
        response = self.post(api, body)
        if body.get("stream"):
            return read(api, STREAM[api](events(response)))
        assert response.status_code == 200, (response.status_code, response.text[:600])
        return read(api, response.json())

    def complete(self, prompt, budget):
        """Greedy continuation of a raw text, in which the control tokens may be spelled out."""
        response = requests.post(self.url + "completions", timeout=600,
                                 json={"model": self.model, "prompt": prompt, "max_tokens": budget, "temperature": 0})
        assert response.status_code == 200, response.text[:600]
        body = response.json()
        return body["choices"][0]["text"], body["usage"]


def with_tools(api, body, *tools):
    """tools: (name, properties of the parameters)."""
    schemas = {name: {"type": "object", "properties": properties, "required": list(properties)} for name, properties in tools}
    about = {name: {"name": name, "description": f"Runs {name}."} for name in schemas}
    if api == MESSAGES:
        body["tools"] = [about[n] | {"input_schema": s} for n, s in schemas.items()]
    elif api == RESPONSES:
        body["tools"] = [{"type": "function", "strict": False} | about[n] | {"parameters": s} for n, s in schemas.items()]
    else:
        body["tools"] = [{"type": "function", "function": about[n] | {"parameters": s}} for n, s in schemas.items()]
    return body


def answered(api, body, reply, results, reasoning=True):
    """The next request: the assistant's turn as it came, with or without its reasoning, and one result per call."""
    turn = reply.turn
    if not reasoning:
        turn = [{k: v for k, v in turn[0].items() if k != "reasoning_content"}] if api == CHAT else \
            [item for item in turn if item["type"] not in ("reasoning", "thinking")]
    ids = [c[0] for c in reply.calls]
    if api == CHAT:
        new = turn + [{"role": "tool", "tool_call_id": i, "content": r} for i, r in zip(ids, results, strict=True)]
    elif api == RESPONSES:
        new = turn + [{"type": "function_call_output", "call_id": i, "output": r} for i, r in zip(ids, results, strict=True)]
    else:
        new = [{"role": "assistant", "content": turn}, {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": i, "content": r} for i, r in zip(ids, results, strict=True)]}]
    return body | {MESSAGE_LIST[api]: body[MESSAGE_LIST[api]] + new}


def read(api, data):
    used = data["usage"]
    if api == CHAT:
        choice, = data["choices"]
        message = choice["message"]
        calls = [(c["id"], c["function"]["name"], json.loads(c["function"]["arguments"])) for c in message.get("tool_calls") or []]
        reasoning, text, finish, turn = message.get("reasoning_content") or "", message.get("content") or "", choice["finish_reason"], [message]
    elif api == RESPONSES:
        turn = data["output"]
        inner = {kind: "".join(p["text"] for o in turn if o["type"] == kind for p in o["content"]) for kind in ("reasoning", "message")}
        calls = [(o["call_id"], o["name"], json.loads(o["arguments"])) for o in turn if o["type"] == "function_call"]
        reasoning, text = inner["reasoning"], inner["message"]
        finish = data["status"] if data["status"] == "incomplete" else "tool_calls" if calls else "stop"
    else:
        turn = data["content"]
        reasoning, text = ("".join(b[kind] for b in turn if b["type"] == kind) for kind in ("thinking", "text"))
        calls = [(b["id"], b["name"], b["input"]) for b in turn if b["type"] == "tool_use"]
        finish = data["stop_reason"]
    if api == MESSAGES:
        cached = used.get("cache_read_input_tokens") or 0
        prompt, completion = used["input_tokens"] + cached + (used.get("cache_creation_input_tokens") or 0), used["output_tokens"]
    else:
        side = ("prompt", "completion") if api == CHAT else ("input", "output")
        prompt, completion = (used[f"{s}_tokens"] for s in side)
        cached = (used.get(f"{side[0]}_tokens_details") or {}).get("cached_tokens") or 0
    assert (FINISH[finish] == "tool") == bool(calls), f"finish {finish} with {len(calls)} calls"
    return Reply(reasoning, text, calls, FINISH[finish], prompt, cached, completion, turn)


# Each of these adds a stream up to the body of the same reply without streaming.

def chat_stream(stream):
    message, calls, finish, usage, ended = {"role": "assistant", "content": ""}, {}, [], [], False
    for event in stream:
        assert not ended, "an event after [DONE]"
        ended = event == "[DONE]"
        if ended:
            continue
        if event.get("usage"):
            usage.append(event["usage"])
        for choice in event["choices"]:
            delta = choice["delta"]
            for key in ("reasoning_content", "content"):
                if delta.get(key):
                    message[key] = message.get(key, "") + delta[key]
            for part in delta.get("tool_calls") or []:
                call = calls.setdefault(part["index"], {"type": "function", "function": {"name": "", "arguments": ""}})
                call["id"] = part.get("id") or call["id"]
                for key, piece in part["function"].items():
                    call["function"][key] += piece or ""
            finish += [choice["finish_reason"]] if choice.get("finish_reason") else []
    assert ended and len(finish) == len(usage) == 1, f"[DONE] {ended}, finish reasons {finish}, usage {usage}"
    if calls:
        message["tool_calls"] = [calls[i] for i in sorted(calls)]
    return {"choices": [{"message": message, "finish_reason": finish[0]}], "usage": usage[0]}


def responses_stream(stream):
    pieces, final = {}, None
    for number, event in enumerate(stream):
        assert final is None and event["sequence_number"] == number, event
        if event["type"].endswith(".delta"):
            pieces[event["output_index"]] = pieces.get(event["output_index"], "") + event["delta"]
        elif event["type"] in ("response.completed", "response.incomplete"):
            final = event["response"]
    whole = {i: o["arguments"] if o["type"] == "function_call" else "".join(p["text"] for p in o["content"]) for i, o in enumerate(final["output"])}
    assert pieces == {i: text for i, text in whole.items() if text}, "the deltas do not add up to the final output"
    return final


def messages_stream(stream):
    blocks, end, last = [], None, None
    for event in stream:
        last = event["type"]
        if last == "content_block_start":
            assert event["index"] == len(blocks), event
            blocks.append(event["content_block"] | {"json": ""})
        elif last == "content_block_delta":
            assert event["index"] == len(blocks) - 1, event
            delta = event["delta"]
            kind = delta["type"].removesuffix("_delta")
            key = "json" if kind == "input_json" else kind
            blocks[-1][key] = blocks[-1].get(key, "") + delta["partial_json" if key == "json" else key]
        elif last == "message_delta":
            end = event
    assert last == "message_stop", f"the stream ends with {last}"
    for block in blocks:
        arguments = block.pop("json")
        if block["type"] == "tool_use":
            block["input"] = json.loads(arguments or "{}")
    return {"content": blocks, "stop_reason": end["delta"]["stop_reason"], "usage": end["usage"]}


STREAM = {CHAT: chat_stream, RESPONSES: responses_stream, MESSAGES: messages_stream}


def ledger(seed, entries):
    """Numbered codes, about 14 tokens a line: (text, codes)."""
    rng = random.Random(seed)
    words = ["amber", "basil", "cedar", "delta", "ember", "fjord", "grove", "hazel", "ivory", "jolly", "kiosk", "lemon", "maple", "noble", "olive", "pearl"]
    codes = [f"{rng.choice(words)}-{rng.choice(words)}-{rng.randint(100, 999)}" for _ in range(entries)]
    return "\n".join(f"Entry {i}: the code is {c}." for i, c in enumerate(codes, 1)), codes


def count_lines(code, lines, purpose=""):
    return user(f"{purpose}Write {lines} lines and nothing else. Line k is the number k, one space, then the code {code}. So the first line is: 1 {code}")
