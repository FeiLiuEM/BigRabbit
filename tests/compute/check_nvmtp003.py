"""Check offline native MTP selection on a Qwen4 NVFP4 checkpoint without a cached draft."""

import argparse
import os

os.environ["HF_HUB_OFFLINE"] = "1"
import torch
from bigrabbit.distributed import DistributedInfo
from bigrabbit.engine.config import EngineConfig
from bigrabbit.engine.resolve import resolve_config

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model")
args = parser.parse_args()


def resolve(**options):
    config = EngineConfig(
        model_path=args.model, tp_info=DistributedInfo(rank=0, size=1),
        dtype=torch.bfloat16, moe_backend="offload", local_files_only=True,
        text_model_only=True, **options,
    )
    resolve_config(config)
    return config


failures = []
for backend in [None, "auto", "triton", "marlin", "flashinfer"]:
    incompatible = backend in ("marlin", "flashinfer")
    config = resolve(**({"nvfp4_backend": backend} if backend else {}))
    actual = (config.speculative_method, config.speculative_num_steps)
    expected = (None, 0) if incompatible else ("mtp", 2)
    print(backend or "default", actual)
    if actual != expected or config.speculative_draft_model_path is not None:
        failures.append(f"{backend}: expected {expected}, got {actual}")
    if backend and config.nvfp4_backend != backend:
        failures.append(f"{backend}: changed to {config.nvfp4_backend}")
    if incompatible:
        try:
            resolve(nvfp4_backend=backend, speculative_method="mtp")
        except ValueError as error:
            if "mtp" not in str(error).lower():
                raise
            print(backend, "explicit MTP rejected", error)
        else:
            failures.append(f"{backend}: explicit MTP accepted")
if failures:
    raise SystemExit("\n".join(failures))
