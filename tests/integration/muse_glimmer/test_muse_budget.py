import json
import re

import pytest

FLAGS = ["--text-model-only", "--max-seq-len-override", "32768"]
QUESTION = ("A shop packs 17 boxes with 23 pens each, then sells 66 pens. "
            "How many pens remain? Reply with just the number.")


def send(server, api, limit=256, question=QUESTION, **options):
    body = dict(model=server.get("models")["data"][0]["id"], temperature=0, **options)
    if api == "responses":
        body.update(input=question, max_output_tokens=limit)
    else:
        body.update(messages=[{"role": "user", "content": question}], max_tokens=limit)
    if api == "chat/completions" and body.get("stream"):
        body["stream_options"] = {"include_usage": True}
    return server.post(api, body)


def streamed_answer(api, response):
    chunks = [json.loads(line[5:]) for line in response.iter_lines()
              if line.startswith(b"data:") and line[5:].strip() != b"[DONE]"]
    if api == "chat/completions":
        answer = "".join(c["delta"].get("content") or ""
                         for chunk in chunks for c in chunk.get("choices", []))
        usage = next(c["usage"] for c in chunks if c.get("usage"))
        return answer, usage["completion_tokens"]
    if api == "responses":
        answer = "".join(c["delta"] for c in chunks if c["type"] == "response.output_text.delta")
        result = next(c["response"] for c in chunks if c["type"] in ("response.completed", "response.incomplete"))
        return answer, result["usage"]["output_tokens"]
    answer = "".join(c["delta"]["text"] for c in chunks
                     if c["type"] == "content_block_delta" and c["delta"]["type"] == "text_delta")
    usage = next(c["usage"] for c in chunks if c["type"] == "message_delta")
    return answer, usage["output_tokens"]


def full_answer(api, result):
    if api == "chat/completions":
        choice = result["choices"][0]
        message = choice["message"]
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        return (message.get("content") or "", result["usage"]["completion_tokens"],
                reasoning, choice["finish_reason"] == "length")
    tokens = result["usage"]["output_tokens"]
    if api == "responses":
        answer = "".join(p["text"] for item in result["output"] if item["type"] == "message"
                         for p in item["content"] if p["type"] == "output_text")
        return answer, tokens, "", result["status"] == "incomplete"
    answer = "".join(p["text"] for p in result["content"] if p["type"] == "text")
    reasoning = "".join(p["thinking"] for p in result["content"] if p["type"] == "thinking")
    return answer, tokens, reasoning, result["stop_reason"] == "max_tokens"


def check_answer(answer, tokens, limit=256, check_count=True):
    assert 0 < tokens <= limit
    assert not re.search(r"<\||\|>|</?think>|</?tool_call>", answer), answer
    if check_count:
        assert re.search(r"\b325\b", answer), answer


@pytest.mark.parametrize("api", ["chat/completions", "responses", "messages"])
@pytest.mark.parametrize("stream", [False, True])
def test_short_answer(server, api, stream):
    response = send(server, api, stream=stream)
    response.raise_for_status()
    if stream:
        answer, tokens = streamed_answer(api, response)
    else:
        answer, tokens, _, _ = full_answer(api, response.json())
    check_answer(answer, tokens)


def test_reserve_answer_after_long_reasoning(server):
    question = ("A 7-seat shuttle costs $45 and an 11-seat shuttle costs $67. Unlimited vehicles of each "
                "type are available. All 71 people must ride at once and seats may be empty. What is the "
                "lowest total cost in dollars? Return only the integer answer, without units or explanation.")
    response = send(server, "chat/completions", question=question)
    response.raise_for_status()
    answer, tokens, _, _ = full_answer("chat/completions", response.json())
    assert answer.strip()
    check_answer(answer, tokens, check_count=False)


@pytest.mark.parametrize("api", ["chat/completions", "messages"])
def test_explicit_thinking_budget(server, api):
    def ask(budget, limit=256):
        if api == "chat/completions":
            return send(server, api, limit, thinking_budget=budget)
        return send(server, api, limit, thinking={"type": "enabled", "budget_tokens": budget})

    assert 400 <= ask(-1).status_code < 500
    lengths = []
    for budget, limit in ((8, 256), (0, 16), (0, 256)):
        response = ask(budget, limit)
        response.raise_for_status()
        answer, tokens, reasoning, exhausted = full_answer(api, response.json())
        check_answer(answer, tokens, limit, check_count=not (budget == 0 and exhausted))
        lengths.append(len(reasoning))
    assert lengths[0] <= lengths[1] <= lengths[2], lengths
