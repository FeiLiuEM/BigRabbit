"""Check saved GET /v1/stats responses. Multiple snapshots exclude warmup."""

import argparse
import json
from pathlib import Path


def check(condition, message):
    if not condition:
        raise SystemExit(message)


def draft_windows(spec):
    return {int(size): data["draft"]["windows"] for size, data in spec["windows"].items()}


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--drafter", required=True, choices=("dflash2", "mtp", "none"))
parser.add_argument("--steps", type=int)
parser.add_argument("--limit", metavar="N|none")
parser.add_argument("--active", action="store_true", help="require completed verification")
parser.add_argument("--above-16", action="store_true", help="require drafting with over 16 requests")
parser.add_argument("--limited", action="store_true", help="require skips at the configured limit")
parser.add_argument("snapshots", nargs="+", type=Path, help="JSON files in chronological order")
args = parser.parse_args()

expected = {"drafter": None if args.drafter == "none" else args.drafter}
if args.steps is not None:
    expected["speculative_num_steps"] = args.steps
if args.limit is not None or args.drafter == "dflash2":
    expected["speculative_max_requests"] = None if args.limit in (None, "none") else int(args.limit)
if args.limited and expected.get("speculative_max_requests") is None:
    parser.error("--limited requires --limit N")

for index, path in enumerate(args.snapshots):
    stats = json.loads(path.read_text())
    effective = stats["execution"]["effective"]
    spec = stats["speculative"]
    if index == 0:
        instance = stats["instance_id"]
        before = spec if len(args.snapshots) > 1 else {}
    check(stats["instance_id"] == instance, f"{path} belongs to a different server")
    for key, value in expected.items():
        check(effective[key] == value, f"{path} expected {key}={value}, got {effective[key]}")
    check(spec["enabled"] == (args.drafter != "none"), f"{path} enabled={spec['enabled']}")
    if args.drafter == "dflash2":
        check(spec["dflash_control"] == "adaptive", f"{path} expected adaptive DFlash2")

if args.active or args.above_16:
    rounds = sum(spec["verify_rounds"].values()) - sum(before.get("verify_rounds", {}).values())
    check(rounds > 0, f"Expected new verification rounds, got {rounds}")
    if args.drafter == "dflash2":
        executed = sum(spec["dflash_executed_nominal"].values())
        check(executed > sum(before.get("dflash_executed_nominal", {}).values()), "No DFlash2 execution")

if args.above_16 or args.limited:
    previous = draft_windows(before) if before else {}
    sizes = [n for n, count in draft_windows(spec).items() if count > previous.get(n, 0)]
    largest = max(sizes, default=0)
    skips = spec["fallback_requests"].get("request_limit", 0)
    skips -= before.get("fallback_requests", {}).get("request_limit", 0)
    if args.above_16:
        check(largest > 16, f"No drafting above 16 requests, observed sizes {sizes}")
    if args.limited:
        check(skips > 0, "No requests skipped by the limit")
        check(largest <= expected["speculative_max_requests"], f"Drafting exceeded limit at {largest}")
    elif expected.get("speculative_max_requests") is None:
        check(skips == 0, f"Unexpected request limit skips {skips}")

print(f"PASS {args.drafter} on {instance} across {len(args.snapshots)} snapshot(s)")
