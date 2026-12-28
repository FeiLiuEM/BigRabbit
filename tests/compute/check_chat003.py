import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


PREFIX = """Review this Python function for a teammate maintaining a small inventory service.
It receives one pair per sale and must preserve the order in which products first appear.
Return a short answer using only the Python standard library.

def totals(sales):
    result = {}
    for sku, count in sales:
        result[sku] = count
    return result

"""
DIALOGS = (
    (PREFIX + "Fix the treatment of repeated products.",),
    (PREFIX + "Give an example where this function loses data.",),
    (PREFIX + "What happens with an empty list?",),
    (PREFIX + "Explain the space complexity.",),
    ("请把‘今天的部署推迟到周五’翻译成英文。",),
    ("I have rice and eggs. Suggest a quick dinner.", "Try egg fried rice.",
     "How can I add spinach without making it soggy?"),
    ("Write one SQL query to count orders per customer in orders(customer_id, id).",),
    ("帮我拟一封简短的会议改期通知。", "好的，改到什么时候？", "明天下午三点，地点不变。"),
)
LIMITS = (64, 1, 2, 7, 8, 9, 15, 32)


def events(response, stream):
    if not stream:
        yield json.load(response)
        return
    for line in response:
        if line.startswith(b"data:"):
            data = line[5:].strip()
            if data == b"[DONE]":
                return
            yield json.loads(data)
    raise ValueError("stream ended without [DONE]")


def chat(url, model, job):
    dialog, limit, temp, stream = job
    record = dict(dialog=dialog, max_tokens=limit, temperature=temp, stream=stream)
    messages = [dict(role="assistant" if i % 2 else "user", content=text)
                for i, text in enumerate(DIALOGS[dialog])]
    body = dict(model=model, messages=messages, max_tokens=limit, temperature=temp, stream=stream)
    if stream:
        body["stream_options"] = {"include_usage": True}
    request = Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    text = {"content": "", "reasoning_content": ""}
    finish = count = None
    try:
        with urlopen(request, timeout=180) as response:
            for event in events(response, stream):
                if event.get("error"):
                    raise ValueError(event["error"])
                if event.get("usage"):
                    count = event["usage"].get("completion_tokens")
                for choice in event["choices"]:
                    part = choice["delta" if stream else "message"]
                    for field in text:
                        text[field] += part.get(field) or ""
                    finish = choice.get("finish_reason") or finish
        record.update(finish_reason=finish, completion_tokens=count)
        if not temp:
            record.update(text)
        if not finish:
            raise ValueError("missing finish_reason")
        if count is not None and not 0 <= count <= limit:
            raise ValueError(f"completion_tokens={count} outside [0, {limit}]")
    except HTTPError as error:
        record["error"] = f"{error} {error.read(512).decode(errors='replace')}"
    except Exception as error:
        record["error"] = str(error)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:19226")
    parser.add_argument("--clients", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    api = args.base_url.rstrip("/") + "/v1"
    with urlopen(api + "/models", timeout=60) as response:
        model = json.load(response)["data"][0]["id"]
    jobs = [(i, limit, 0, bool(i % 2)) for i, limit in enumerate(LIMITS)]
    jobs += [((i + 3) % 8, limit, 0.7, not i % 2) for i, limit in enumerate(LIMITS)]
    jobs += [(i, LIMITS[i], 0, not i % 2) for i in (1, 2, 3, 4, 5, 6, 7, 0)]

    def run(job):
        return chat(api + "/chat/completions", model, job)

    results = [run(jobs[0])]
    with ThreadPoolExecutor(args.clients) as pool:
        results.extend(pool.map(run, jobs[1:-2]))
    results.extend(map(run, jobs[-2:]))
    report = dict(model=model, clients=args.clients, results=results)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    failures = [i for i, r in enumerate(results) if "error" in r]
    uncounted = [i for i, r in enumerate(results) if "error" not in r and r["completion_tokens"] is None]
    for i in failures:
        print(i, results[i]["error"])
    print(f"{model=} requests={len(results)} {failures=} {uncounted=}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
