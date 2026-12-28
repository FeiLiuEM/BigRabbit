"""Offline text-to-video requests and the model implementations that serve them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from bigrabbit.distributed import DistributedInfo

from .minimax_h3 import MiniMaxH3
from .preview import Preview
from .wan import Wan

IMPLEMENTATIONS = (MiniMaxH3, Wan)


@dataclass(frozen=True)
class VideoRequest:
    model: Path
    prompt: str
    output: Path
    seed: int
    steps: int
    width: int | None = None
    height: int | None = None
    frames: int | None = None
    execution: str = "streamed-cyclic"
    metrics: Path | None = None
    vae_dtype: str | None = None
    noise_file: Path | None = None
    validate_schedule: Path | None = None
    compile_dit: bool = True
    compile_mode: str = "dynamic"
    preview: Preview | None = None
    tp_info: ClassVar[DistributedInfo] = DistributedInfo(0, 1)


def select(root: Path):
    """Resolve and check a local snapshot before allocating the worker."""
    if not root.is_dir():
        raise FileNotFoundError(f"model directory {root} not found")
    for implementation in IMPLEMENTATIONS:
        if implementation.matches(root):
            implementation.validate_files(root)
            return implementation
    names = ", ".join(implementation.__name__ for implementation in IMPLEMENTATIONS)
    raise ValueError(f"{root} is not a supported video model (supported: {names})")
