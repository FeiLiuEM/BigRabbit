"""Grouped BF16 expert projection on native NVFP4 banks for SM89 and SM120."""

from functools import cache
from pathlib import Path

from .utils import load_jit

NAME = "nvfp4_grouped_pair_short4_wide"


def load_module(build_directory: Path | None = None):
    return load_jit(
        NAME,
        cuda_files=["nvfp4_grouped.cuh", "nvfp4_route.cuh"],
        cuda_wrappers=[
            ("run", "&nvfp4_grouped::run"),
            ("route", "&nvfp4_route::route"),
            ("partition", "&nvfp4_route::partition"),
        ],
        extra_cuda_cflags=["-gencode=arch=compute_120a,code=sm_120a"],
        build_directory=str(build_directory) if build_directory else None,
    )


module = cache(load_module)
