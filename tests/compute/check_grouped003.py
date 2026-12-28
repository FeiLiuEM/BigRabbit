"""Check a br serve NVFP4 offload run from nsys stats --report cuda_gpu_kern_sum --format csv."""

import argparse
import csv
from itertools import dropwhile
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("backend", choices=["triton", "auto"])
parser.add_argument("profile", type=Path)
args = parser.parse_args()

calls = {"short_grouped": 0, "grouped": 0}
nvfp4 = 0
with args.profile.open() as stream:
    rows = dropwhile(lambda line: not line.startswith("Time (%),"), stream)
    for row in csv.DictReader(rows):
        name = row["Name"]
        if "nvfp4" in name:
            nvfp4 += int(row["Instances"])
        for kernel in calls:
            if f"nvfp4_grouped::{kernel}<" in name:
                calls[kernel] += int(row["Instances"])

if not nvfp4:
    raise SystemExit("No NVFP4 kernel activity in profile")
print(args.backend, calls)
if args.backend == "triton" and any(calls.values()):
    raise SystemExit("Forced Triton ran grouped CUDA matrix kernels")
if args.backend == "auto" and not any(calls.values()):
    raise SystemExit("Auto did not exercise grouped CUDA matrix kernels")
