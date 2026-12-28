import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen


def prompts():
    for limit in (1, 7, 8, 9, 15):
        yield "Write the integers from 1 to 100, separated by commas.", limit
    yield "用一句话解释为什么冬天白天会变短。", 127
    rows = "\n".join(f"Part {i:03d} costs {i * 7 + 13} cents." for i in range(96))
    yield rows + "\nWhat are the prices of parts 003, 049 and 095 in cents?", 129
    yield "Find the one different status code.\n" + "200 OK\n" * 48 + "404 Missing\n" + "200 OK\n" * 48, 63
    yield "Write a Python function that merges two sorted lists. Include an example.", 257


def query(api, model, messages, limit):
    data = dict(model=model, temperature=0, stream=False, messages=messages, max_tokens=limit)
    req = Request(api + "/chat/completions", json.dumps(data).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as response:
        obj = json.load(response)
    if obj.get("error"):
        raise ValueError(obj["error"])
    choice = obj["choices"][0]
    msg = choice["message"]
    if not choice.get("finish_reason"):
        raise ValueError("missing finish_reason")
    return dict(content=msg.get("content"), reasoning_content=msg.get("reasoning_content"),
                token_ids=choice.get("token_ids", msg.get("token_ids")),
                finish_reason=choice["finish_reason"],
                completion_tokens=(obj.get("usage") or {}).get("completion_tokens"))


def save_cases(call):
    for prompt, limit in prompts():
        call([dict(role="user", content=prompt)], limit)
    history = []
    for prompt in ("Remember the code name Maple and the date April 6. Reply briefly.",
                   "Move the date forward by two days. What date is it now?",
                   "Give the original name and the revised date in one line."):
        history = history + [dict(role="user", content=prompt)]
        reply = call(history, 257)
        history = history + [dict(role="assistant", content=reply["content"] or "")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("save", "check"))
    parser.add_argument("file", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:19226")
    parser.add_argument("--output", type=Path, help="Optional check results")
    args = parser.parse_args()
    api = args.base_url.rstrip("/") + "/v1"
    with urlopen(api + "/models", timeout=60) as response:
        model = json.load(response)["data"][0]["id"]
    cases = []

    def call(messages, limit):
        reply = query(api, model, messages, limit)
        cases.append(dict(messages=messages, max_tokens=limit, reply=reply))
        print(len(cases), limit, reply["completion_tokens"], reply["finish_reason"],
              "token_ids" if reply["token_ids"] is not None else "text", flush=True)
        return reply

    mismatches = 0
    output = args.output
    if args.action == "save":
        save_cases(call)
        output = args.file
    else:
        baseline = json.loads(args.file.read_text(encoding="utf-8"))
        for case in baseline["cases"]:
            actual = call(case["messages"], case["max_tokens"])
            for field, expected in case["reply"].items():
                value = actual[field]
                if value == expected:
                    continue
                mismatches += 1
                if isinstance(expected, (str, list)) and isinstance(value, type(expected)):
                    first = next((i for i, (a, b) in enumerate(zip(expected, value)) if a != b),
                                 min(len(expected), len(value)))
                    print(f"  {field} differs at index {first}, lengths {len(expected)} / {len(value)}")
                else:
                    print(f"  {field} differs")
    if output:
        output.write_text(json.dumps(dict(model=model, cases=cases), ensure_ascii=False,
                                     indent=2) + "\n", encoding="utf-8")
    print(f"{model=} requests={len(cases)} {mismatches=}")
    return int(bool(mismatches))


if __name__ == "__main__":
    raise SystemExit(main())
