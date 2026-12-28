import argparse
import json
import time
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:19226")
    api = parser.parse_args().base_url.rstrip("/") + "/v1"

    def request(path, body=None):
        data = json.dumps(body).encode() if body else None
        req = Request(api + path, data, {"Content-Type": "application/json"})
        with urlopen(req, timeout=180) as response:
            return json.load(response)

    def counts():
        stats = request("/stats")["speculative"]
        return stats["verify_steps"], stats["dflash_short_rounds"]

    model = request("/models")["data"][0]["id"]
    prompts = ((0, "Write a Python function to merge two sorted lists and explain each step."),
               (0.8, "Tell a short story about a lighthouse keeper who finds a map in a bottle."),
               (0, "Explain how a bicycle gearbox works to a beginner, using an uphill ride as an example."))
    failed = False
    before = counts()
    for temperature, prompt in prompts:
        body = dict(model=model, temperature=temperature, max_tokens=64, stream=False,
                    messages=[dict(role="user", content=prompt)])
        if temperature:
            body["top_p"] = 0.9
        reply = request("/chat/completions", body)
        tokens = reply["usage"]["completion_tokens"]
        reason = reply["choices"][0]["finish_reason"]
        after = counts()
        for _ in range(5):
            time.sleep(1)
            previous, after = after, counts()
            if after == previous and after[0] > before[0]:
                break
        verify = after[0] - before[0]
        short = after[1] - before[1]
        ok = (1 < tokens <= body["max_tokens"] and reason in ("length", "stop")
              and verify > 0 and (short == 0 if temperature else short > 0))
        print(f"{temperature=} {tokens=} {reason=} verify_steps_delta={verify} "
              f"dflash_short_rounds_delta={short} {ok=}", flush=True)
        failed |= not ok
        before = after
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
