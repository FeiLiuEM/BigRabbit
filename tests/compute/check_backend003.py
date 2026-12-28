"""Check the expert backends advertised by /v1/cache/status for NVFP4 offload."""

import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("backend", choices=["triton", "auto"])
parser.add_argument("cache", type=Path)
args = parser.parse_args()

ranks = json.loads(args.cache.read_text())["geometry"]["experts"]["ranks"]
expected = {"triton"}
if args.backend == "auto":
    expected.add("nvfp4_grouped")
if not ranks:
    raise SystemExit("No expert ranks reported")
for index, rank in enumerate(ranks):
    actual = rank["kernel_backend"]
    if set(actual) != expected:
        raise SystemExit(f"Rank {index}: expected {sorted(expected)}, got {actual}")
print(args.backend, sorted(expected), len(ranks), "rank(s)")
