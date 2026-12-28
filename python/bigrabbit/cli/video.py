"""Generate a Wan2.1 video or MiniMax-H3 video with stereo sound from a text prompt, offline, on one GPU."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

from bigrabbit.gpu_select import assign_gpu, single_gpu_arg


def reference_file(value):
    path = Path(value)
    if path.suffix != ".npz" or not path.is_file():
        raise argparse.ArgumentTypeError("expected an existing .npz file")
    return path


def add_comparison_args(p):
    p.add_argument("--compile-dit", action=argparse.BooleanOptionalAction, default=True,
                   help="compile video transformer blocks with torch.compile (on by default)")
    p.add_argument("--compile-mode", choices=("dynamic", "static", "auto"), default="dynamic",
                   help="DiT shape policy (default dynamic). 'auto' uses PyTorch automatic shapes. "
                        "Use --no-compile-dit to disable compilation.")
    p.add_argument("--vae-dtype", choices=["bf16", "fp32"], help="decoder precision (default: model-specific)")
    p.add_argument("--disable-tf32", action="store_true", help="disable TF32 for CUDA matmuls and convolutions")
    p.add_argument("--noise-file", type=reference_file, help="initial float32 noise arrays (.npz)")
    p.add_argument("--validate-schedule", type=reference_file, help="expected float32 sigma arrays (.npz)")


def add_preview_args(p):
    p.add_argument("--preview-decoder", type=Path, help="local tiny video decoder weights")
    p.add_argument("--preview-buffer-mib", type=int, default=16, help="size of each preview transfer slot in MiB")


def validate_preview_args(p, ns):
    if ns.preview_decoder and not ns.preview_decoder.is_file():
        p.error("--preview-decoder must be an existing file")
    if ns.preview_buffer_mib < 1:
        p.error("--preview-buffer-mib must be positive")


def configure_video(ns):
    assign_gpu(ns.gpu)
    if ns.disable_tf32:
        import torch

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    return {"compile_dit": ns.compile_dit, "compile_mode": ns.compile_mode, "vae_dtype": ns.vae_dtype,
            "noise_file": ns.noise_file, "validate_schedule": ns.validate_schedule}


def main(argv: list[str] | None = None, prog: str = "br video") -> int:
    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    p.add_argument("--model", required=True, type=Path, help="local Wan2.1 or MiniMax-H3 snapshot directory")
    p.add_argument("--prompt", required=True, help="text describing the video and its sound")
    p.add_argument("--output", required=True, type=Path, help="MP4 or WebM file to write")
    p.add_argument("--gpu", type=single_gpu_arg, default=None,
                   help="a GPU UUID (GPU-xxxx..., as nvidia-smi -L prints) or an nvidia-smi index "
                        "(default: the first visible GPU)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=50,
                   help="steps (H3 includes the end point), at least 2 (default: 50)")
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--frames", type=int)
    p.add_argument("--dtype", choices=["bf16"], default="bf16")
    add_comparison_args(p)
    add_preview_args(p)
    p.add_argument("--preview", type=Path, help="replace this MP4 with the latest silent preview")
    p.add_argument("--preview-every", type=int, default=1, help="attempt a preview every N video updates")
    p.add_argument("--metrics", type=Path, help="write a JSON timing report")
    p.add_argument("--execution", choices=["resident-eager", "resident-graph", "streamed-eager",
                                            "streamed-sync", "streamed-cyclic", "streamed-disk", "streamed-graph"],
                   default="streamed-cyclic")
    ns = p.parse_args(argv)
    if (ns.width is None) != (ns.height is None):
        p.error("specify --width and --height together")
    for name in ("width", "height", "frames"):
        value = getattr(ns, name)
        if value is not None and value < 1:
            p.error(f"--{name} must be positive")
    if not -2**63 <= ns.seed < 2**64:
        p.error("--seed must be in [-2**63, 2**64)")
    if ns.steps < 2:
        p.error("--steps needs at least 2 sampling points (the end point included)")
    if not ns.prompt.strip():
        p.error("--prompt must not be empty")
    output = ns.output.absolute()
    if output.suffix not in (".mp4", ".webm"):
        p.error("--output must end in .mp4 or .webm")
    if not output.parent.is_dir():
        p.error(f"--output directory {output.parent} does not exist")
    if ns.metrics and (not ns.metrics.parent.is_dir() or ns.metrics.resolve() == output.resolve()
                       or ns.metrics.is_dir()):
        p.error("--metrics needs a separate file in an existing directory")
    for flag, path in (("--noise-file", ns.noise_file), ("--validate-schedule", ns.validate_schedule)):
        if path and (path.resolve() == output.resolve() or (ns.metrics and path.resolve() == ns.metrics.resolve())):
            p.error(f"{flag} must be separate from output and metrics")
    validate_preview_args(p, ns)
    if bool(ns.preview) != bool(ns.preview_decoder) or (not ns.preview and ns.preview_every != 1):
        p.error("supply both --preview and --preview-decoder to enable previews")
    if ns.preview_every < 1:
        p.error("--preview-every must be positive")
    if ns.preview:
        if ns.preview.suffix != ".mp4" or not ns.preview.parent.is_dir() or ns.preview.is_dir():
            p.error("--preview needs an MP4 file in an existing directory")
        paths = (output, ns.metrics, ns.preview_decoder, ns.noise_file, ns.validate_schedule)
        if any(ns.preview.resolve() == path.resolve() for path in paths if path):
            p.error("--preview needs a separate path")
        if any(ns.preview_decoder.resolve() == path.resolve() for path in (output, ns.metrics) if path):
            p.error("--preview-decoder needs a separate path")
    if not video_available(prog):
        return 1
    try:
        options = configure_video(ns)
    except ValueError as exc:
        p.error(str(exc))

    from bigrabbit.scheduler.video import generate
    from bigrabbit.video import VideoRequest

    if ns.preview:
        from bigrabbit.video.preview import Preview, latest_file

        options["preview"] = Preview(ns.preview_decoder, latest_file(ns.preview), ns.preview_every, ns.preview_buffer_mib)
    print(generate(VideoRequest(ns.model.absolute(), ns.prompt, output, ns.seed, ns.steps,
                                ns.width, ns.height, ns.frames, ns.execution, ns.metrics, **options)))
    return 0


def video_available(prog: str) -> bool:
    missing = [name for name in ("diffusers", "accelerate", "av") if importlib.util.find_spec(name) is None]
    if missing:
        print(f"{prog} needs {', '.join(missing)}; install them with: pip install 'bigrabbit[video]'",
              file=sys.stderr)
        return False
    return True
