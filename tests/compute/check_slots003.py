"""Check the final automatic request capacity on the RTX 5070 Ti Glimmer Q4 run."""

import argparse
import ast
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("stats", type=Path, help="saved /v1/stats")
parser.add_argument("log", type=Path, help="br serve output")
args = parser.parse_args()

stats = json.loads(args.stats.read_text())
if "5070 Ti" not in stats["gpus"][0]["name"] or "Glimmer-1.5-30B-INT4-Q4_K" not in stats["model"]["id"]:
    raise SystemExit("Expected a 5070 Ti Glimmer Q4 capture")

final = None
with args.log.open() as stream:
    for line in stream:
        if "Shared runtime holds" in line and "'max_running_requests'" in line:
            final = ast.literal_eval(line[line.index("{"):line.rindex("}") + 1])
if final is None:
    raise SystemExit("Missing final capacity after graph and prefill allocation")
for key, target in [("requested_running_requests", None), ("default_running_requests", 54),
                    ("max_running_requests", 54)]:
    if final[key] != target:
        raise SystemExit(f"{key}: expected {target}, got {final[key]}")
print("Glimmer Q4 automatic capacity", final["max_running_requests"])
