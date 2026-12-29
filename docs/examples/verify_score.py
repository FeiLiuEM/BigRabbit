"""Run against an idle, dedicated server. Example: python3 verify_score.py http://127.0.0.1:1919"""
import argparse
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("url")
parser.add_argument("--tokens", type=int, default=100000, help="approximate background prompt length")
args = parser.parse_args()
group = uuid.uuid4().hex
ticket = "Ticket: I was billed twice. Order history:" + " one" * 370
question = "\nIs this a billing issue? A: yes, B: no. Answer:"
ids = [33, 32, 33]
cursor = 0


def api(path, **body):
    data = json.dumps(body).encode() if body else None
    req = Request(args.url.rstrip("/") + "/v1/" + path, data, {"Content-Type": "application/json"})
    with urlopen(req, timeout=3600) as response:
        return json.load(response)


def history():
    global cursor
    page = api(f"requests?since={cursor}&limit=100")
    cursor = page["next_cursor"]
    return page["entries"]


def records(label, count):
    rows = []
    deadline = time.monotonic() + 10
    while len(rows) < count:
        rows.extend(r for r in history() if r["path"] in ("/v1/score", "/v1/completions"))
        if len(rows) < count:
            assert time.monotonic() < deadline, f"{label}: missing request records"
            time.sleep(0.05)
    assert len(rows) == count, "Run on a dedicated server"
    for r in rows:
        print(f"{label:10} {r['path']:15} prompt={r['prompt_tokens']} hit={r['cached_prompt_tokens']} "
              f"prefill={r['prefill_tokens']} computed={r['engine']['computed_tokens']} "
              f"output={r['engine']['output_tokens']} ms={r['duration_ms']}", flush=True)
    return rows


def generate(text, limit, key):
    api("completions", model=model, prompt=text, cache_group=key, temperature=0, max_tokens=limit)
    return time.monotonic()


def score(text=ticket + question, key=group):
    reply = api("score", prompt=text, cache_group=key, token_ids=ids)
    entries = reply["results"][0]["logprobs"]
    assert [item["token_id"] for item in entries] == ids, entries
    return reply["usage"]["prompt_tokens"], [item["logprob"] for item in entries], time.monotonic()


def verify(label, samples, reference=None, cold=False, load=False):
    rows = records(label, len(samples) + int(load))
    if load:
        generation, = [r for r in rows if r["path"] == "/v1/completions"]
        assert generation["cached_prompt_tokens"] == 0 and generation["engine"]["output_tokens"] > 0
    scores = [r for r in rows if r["path"] == "/v1/score"]
    assert len(scores) == len(samples)
    hit, expected = reference or (scores[0]["cached_prompt_tokens"], samples[0][1])
    assert hit == 0 if cold else hit > 0
    for row, (tokens, _, _) in zip(scores, samples):
        assert row["prompt_tokens"] == tokens and row["cached_prompt_tokens"] == hit, row["id"]
        assert row["engine"]["computed_tokens"] == row["prefill_tokens"] == tokens - hit >= 1, row["id"]
        assert row["completion_tokens"] == row["engine"]["output_tokens"] == 0, row["id"]
    delta = max(abs(a - b) for _, values, _ in samples for a, b in zip(values, expected))
    duplicate = max(abs(values[0] - values[2]) for _, values, _ in samples)
    print(f"{label}: n={len(samples)} logprobs={expected} max_diff={delta} duplicate_diff={duplicate}")
    assert delta == duplicate == 0, label
    return hit, expected


model = api("models")["data"][0]["id"]
while history():
    pass
generate(ticket, 1, group)
seed, = records("seed", 1)
assert seed["path"] == "/v1/completions" and seed["cached_prompt_tokens"] == 0

# A second score would see a longer hit if the first had published this extension.
extended = ticket + " two" * 160 + question
verify("extension", [score(extended), score(extended)])
verify("isolated", [score(extended, uuid.uuid4().hex)], cold=True)
baseline = verify("serial", [score() for _ in range(3)])

with ThreadPoolExecutor(max_workers=5) as pool:
    def burst():
        pending = [pool.submit(score) for _ in range(4)]
        return [task.result() for task in pending]

    verify("parallel", burst(), baseline)
    background = pool.submit(generate, " two" * args.tokens, 256, uuid.uuid4().hex)
    while not api("stats")["requests"]["running"]:
        if background.done():
            background.result()
            raise RuntimeError("Missed the background request. Increase --tokens.")
        time.sleep(0.01)
    samples = burst()
    finished = background.result()
    overlap = sum(end < finished for _, _, end in samples)
    print(f"Scores returned before background completion: {overlap}/{len(samples)}")
    verify("under load", samples, baseline, load=True)
    assert overlap > 0, "No scores finished during generation"
verify("after", [score()], baseline)
print("PASS")
