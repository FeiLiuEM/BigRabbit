"""Check the draft file shown by br start --plan for a sharded Qwen4 GGUF."""

import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("plan", type=Path, help="saved br start --plan output")
parser.add_argument("--exit-code", type=int, required=True)
args = parser.parse_args()

if args.exit_code != 0:
    raise SystemExit(f"br start --plan failed with exit {args.exit_code}")
draft = "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"
if draft not in args.plan.read_text():
    raise SystemExit(f"Missing DFlash2 draft in plan: {draft}")
print(draft)
