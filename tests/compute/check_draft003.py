"""Check saved /v1/stats or the CLI error for explicit MTP with a DFlash window."""

import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("case", choices=["default", "offline", "steps", "none", "plain", "conflict"])
parser.add_argument("capture", type=Path)
parser.add_argument("--exit-code", type=int, help="br serve exit code for conflict")
parser.add_argument("--replayssm", choices=["on", "off"], help="explicit ReplaySSM selection")
parser.add_argument("--verified", action="store_true", help="require verification after generation")
args = parser.parse_args()


def expect(field, observed, expected):
    if observed != expected:
        raise SystemExit(f"{field}: expected {expected!r}, got {observed!r}")


capture = args.capture.read_text()
if args.case == "conflict":
    if args.exit_code is None:
        parser.error("conflict requires --exit-code")
    if args.exit_code == 0 or "--dflash-attention-window requires --speculative-draft-model-path" not in capture:
        raise SystemExit(f"Expected an MTP/window conflict, got exit {args.exit_code}: {capture[-300:]}")
    raise SystemExit(0)

stats = json.loads(capture)
execution = stats["execution"]
requested = execution["requested"]
effective = execution["effective"]
spec = stats["speculative"]
case = args.case

expect("method", requested["speculative_method"], "none" if case == "none" else None)
expect("steps requested", requested["speculative_num_steps"], 3 if case == "steps" else None)
expect("limit requested", requested["speculative_max_requests"], None)
drafter = {"default": "dflash2", "offline": "mtp", "steps": "mtp"}.get(case)
expect("drafter", effective["drafter"], drafter)
expect("enabled", spec["enabled"], drafter is not None)
expect("limit", effective["speculative_max_requests"], 16 if case == "offline" else None)
if case == "default":
    expect("control", spec["dflash_control"], "adaptive")
else:
    expect("steps", effective["speculative_num_steps"], {"offline": 2, "steps": 3}.get(case, 0))

if case in ("offline", "plain") and not execution["fallback_reasons"]:
    raise SystemExit("Missing automatic fallback reason")
if args.replayssm:
    expect("ReplaySSM", stats["gdn_replayssm"]["active"], args.replayssm == "on")
rounds = spec["verify_rounds"]
total = rounds["inwave"] + rounds["outwave"]
if args.verified and total == 0:
    raise SystemExit("No speculative verification rounds")
if drafter is None:
    expect("verification rounds", total, 0)
print(case, drafter, effective["speculative_num_steps"], effective["speculative_max_requests"], rounds)
