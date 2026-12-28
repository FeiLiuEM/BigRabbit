import argparse
import json
import time
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--steps", type=int, choices=(4, 15))
    args = parser.parse_args()
    api = args.base_url.rstrip("/") + "/v1"

    def request(path, body=None):
        data = json.dumps(body).encode() if body else None
        req = Request(api + path, data, {"Content-Type": "application/json"})
        with urlopen(req, timeout=180 if body else 10) as response:
            return json.load(response)

    def stats():
        s = request("/stats")["speculative"]
        assert s["dflash_control"] == "adaptive", s["dflash_control"]
        return s

    model = request("/models")["data"][0]["id"]
    before = stats()
    steps = args.steps or before["max_draft_steps"]
    lengths = {min(n, steps) for n in (0, 2, 4, 8, 15)}
    prompts = ("List every integer from 1 to 300 in order, separated by spaces. Do not abbreviate.",
               "Write the first 300 positive even numbers separated by commas. Do not skip entries.")
    for index, prompt in enumerate(prompts, 1):
        body = dict(model=model, messages=[dict(role="user", content=prompt)],
                    stream=False, temperature=0, max_tokens=192)
        reply = request("/chat/completions", body)
        tokens = reply["usage"]["completion_tokens"]
        reason = reply["choices"][0]["finish_reason"]
        assert 1 < tokens <= body["max_tokens"] and reason in ("stop", "length"), (tokens, reason)
        for _ in range(20):
            after = stats()
            decisions = after["dflash_decisions"]
            if decisions > before["dflash_decisions"] and after["dflash_samples"] == decisions:
                break
            time.sleep(0.25)
        else:
            raise AssertionError((index, decisions, after["dflash_samples"]))

        def delta(field):
            return after[field] - before[field]

        hist = after["dflash_executed_nominal"]
        old = before["dflash_executed_nominal"]
        counts = {int(k): hist.get(k, 0) - old.get(k, 0) for k in hist.keys() | old.keys()}
        warmup = delta("dflash_warmup_rounds")
        init = delta("dflash_init_rounds")
        warmup_ms = delta("dflash_warmup_ms")
        init_ms = delta("dflash_init_ms")
        total_ms = delta("dflash_round_ms")
        print(f"{index=} {tokens=} {reason=} {counts=} {warmup=} {init=} "
              f"{warmup_ms=} {init_ms=} {total_ms=}", flush=True)
        assert sum(hist.values()) == decisions and sum(counts.values()) == delta("dflash_decisions")
        assert min(counts.values()) >= 0 and total_ms > 0
        if index == 1:
            assert warmup == init == len(lengths)
            assert all(counts.get(n, 0) >= 2 for n in lengths), lengths
            assert warmup_ms > 0 and init_ms > 0 and total_ms >= warmup_ms + init_ms
        else:
            assert warmup == init == warmup_ms == init_ms == 0
        before = after


if __name__ == "__main__":
    main()
