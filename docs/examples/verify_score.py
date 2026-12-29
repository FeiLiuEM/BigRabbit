"""Compare Qwen4 scores on an otherwise idle hybrid server with prefix caching."""

import argparse
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen


TICKET = "A = billing. B = delivery.\nTicket: I was charged twice.\nAnswer with A or B.\n"
PREFIX = "Ticket: My package is late.\nAnswer: B\n" * 32
IDS = [33, 32, 33]
LOAD_OUTPUT = 256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="server root, e.g. http://127.0.0.1:1919")
    parser.add_argument("--tokens", type=int, default=100_000, help="approximate load prompt size")
    args = parser.parse_args()

    def call(path, **body):
        data = json.dumps(body).encode() if body else None
        req = Request(args.url.rstrip("/") + "/v1/" + path, data, {"Content-Type": "application/json"})
        with urlopen(req, timeout=1800) as response:
            return json.load(response)

    stats = call("stats")
    model = stats["model"]["id"]
    backend = stats["execution"]["effective"]["moe_backend"]
    runtime = call("cache/status")["prefix_cache"]["runtime"]
    print(f"{model}  backend={backend}  readout_tile_tokens={runtime['readout_tile_tokens']}")
    if backend != "hybrid":
        parser.error("start the server with --moe-backend hybrid")
    max_input = stats["model"]["ctx"] - LOAD_OUTPUT
    if not 0 < args.tokens <= max_input:
        parser.error(f"choose --tokens in 1..{max_input} or increase the server context")

    def score(prompt=TICKET):
        start = time.monotonic()
        (result,) = call("score", prompt=prompt, token_ids=IDS)["results"]
        end = time.monotonic()
        entries = result["logprobs"]
        if result["index"] != 0 or [e["token_id"] for e in entries] != IDS:
            raise ValueError(f"unexpected result order: {result}")
        values = [e["logprob"] for e in entries]
        if not all(map(math.isfinite, values)) or values[0] != values[2]:
            raise ValueError(f"invalid or inconsistent duplicate scores: {values}")
        return values, start, end

    def generate(prompt, limit):
        start = time.monotonic()
        reply = call("completions", model=model, prompt=prompt, temperature=0, max_tokens=limit)
        return reply["id"], start, time.monotonic()

    def report(label, request):
        entries = call("requests?since=0&limit=512")["entries"]
        row = next(e for e in entries if e["id"] == request[0])
        print(f"{label}: input={row['prompt_tokens']}  cached={row['cached_prompt_tokens']}  "
              f"prefill={row['prefill_tokens']}  output={row['completion_tokens']}")
        return row

    def compare(label, reference, probes):
        delta = max(abs(x - y) for values, _, _ in probes for x, y in zip(reference, values))
        print(f"{label}: requests={len(probes)}  max_abs_diff={delta}")
        return delta == 0

    def overlap(requests):
        seconds = min(r[2] for r in requests) - max(r[1] for r in requests)
        print(f"  common HTTP interval={max(0, seconds) * 1000:.3f} ms")
        return seconds > 0

    warm = score(PREFIX + TICKET)[0]
    print(f"Prefixed ticket  token_ids={IDS}  logprobs={warm}")
    generate(PREFIX, 1)
    row = report("prefix reuse", generate(PREFIX + TICKET, 1))
    ok = row["cached_prompt_tokens"] > 0
    ok &= compare("after generation", warm, [score(PREFIX + TICKET)])

    reference = score()[0]
    print(f"Short ticket  token_ids={IDS}  logprobs={reference}")
    ok &= compare("serial", reference, [score() for _ in range(3)])
    with ThreadPoolExecutor(max_workers=5) as pool:
        def burst():
            jobs = [pool.submit(score) for _ in range(4)]
            return [job.result() for job in jobs]

        probes = burst()
        ok &= compare("concurrent", reference, probes)
        ok &= overlap(probes)

        # Fresh input keeps a second run from reusing the entire load prompt.
        words = "the day sun rain tree river road book sky sea home new old red green blue".split()
        prompt = " ".join(random.choices(words, k=args.tokens))
        before = call("stats")["requests"]["prefill_tokens_total"]
        load = pool.submit(generate, prompt, LOAD_OUTPUT)
        while not load.done():
            counts = call("stats")["requests"]
            computed = counts["prefill_tokens_total"] - before
            if counts["running"] or computed > 0:
                break
            time.sleep(0.1)
        else:
            load.result()
            raise SystemExit("Load finished before any running request or prefill was observed")
        print(f"before probes: running={counts['running']}  computed_prefill={computed}")
        probes = burst()
        generation = load.result()
        row = report("load", generation)
        ok &= row["cached_prompt_tokens"] == 0
        ok &= row["prefill_tokens"] > 0 and row["completion_tokens"] > 0
        ok &= compare("load probes", reference, probes)
        overlap([*probes, generation])
        completed = sum(end < generation[2] for _, _, end in probes)
        print(f"  completed_before_generation_end={completed}/{len(probes)}")
        ok &= completed > 0
        ok &= compare("after load", reference, [score()])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
