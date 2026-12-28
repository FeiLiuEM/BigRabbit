import argparse
import json
from pathlib import Path
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--base-url")
    source.add_argument("--stats", type=Path)
    parser.add_argument("--expect-drafter", default="mtp")
    parser.add_argument("--expect-backend", required=True)
    parser.add_argument("--expect-steps", type=int, required=True)
    parser.add_argument("--expect-limit", type=json.loads, metavar="N|null", required=True)
    parser.add_argument("--require-over-16", action="store_true")
    args = parser.parse_args()

    if args.stats:
        stats = json.loads(args.stats.read_text(encoding="utf-8"))
    else:
        with urlopen(args.base_url.rstrip("/") + "/v1/stats", timeout=15) as response:
            stats = json.load(response)

    expected = dict(drafter=args.expect_drafter,
                    moe_backend=None if args.expect_backend == "null" else args.expect_backend,
                    speculative_num_steps=args.expect_steps,
                    speculative_max_requests=args.expect_limit)
    effective = stats["execution"]["effective"]
    actual = {key: effective[key] for key in expected}
    print(json.dumps(actual))
    if actual != expected:
        raise SystemExit("expected " + json.dumps(expected))

    if args.require_over_16:
        windows = stats["speculative"]["windows"]
        counts = {n: item["draft"]["windows"] for n, item in windows.items()
                  if int(n) > 16 and item.get("draft", {}).get("windows", 0) > 0}
        if not counts:
            raise SystemExit("No recorded draft windows above 16 concurrent requests")
        print("draft windows", json.dumps(counts))


if __name__ == "__main__":
    main()
