"""Hugging Face checkpoint files shared by the launcher and weight loaders."""

from pathlib import Path

from huggingface_hub import snapshot_download
from tqdm.asyncio import tqdm

CHECKPOINT_FILES = ["*.safetensors", "*.json", "*.model", "*.txt", "*.jinja", "*.py"]

QWEN4_DRAFT = ("gufo-org/Qwen4-35B-A3B-DFlash2-GGUF", "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf")
FLASH_NEXT_DRAFT = ("incoai/Qwen3.8-Flash-Next-DFlash2-GGUF", "Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf")
GLIMMER_DRAFT = ("meta-models/Muse-Glimmer-1.5-30B-GGUF", "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")


class DisabledTqdm(tqdm):
    def __init__(self, *args, **kwargs):
        kwargs.pop("name", None)
        kwargs["disable"] = True
        super().__init__(*args, **kwargs)


def companion_file(model_path: str, repo: str, filename: str, cache_dir: str | None,
                   local_files_only: bool) -> str:
    """Prefer a file supplied alongside the checkpoint, then a cached copy, before going online."""
    from huggingface_hub import constants, hf_hub_download, try_to_load_from_cache

    target = Path(model_path)
    local = (target.parent if target.is_file() else target) / filename
    if local.is_file():
        return str(local)
    cached = try_to_load_from_cache(repo, filename, cache_dir=cache_dir)
    if isinstance(cached, str):
        return cached
    if local_files_only or constants.HF_HUB_OFFLINE:
        raise FileNotFoundError(f"offline and {filename} is not cached")
    from bigrabbit.utils import init_logger

    init_logger(__name__).info_rank0(f"Downloading {repo}/{filename}")
    try:
        return hf_hub_download(repo, filename, cache_dir=cache_dir)
    except Exception as exc:  # Hub transport, authentication and disk errors
        raise OSError(f"could not download {repo}/{filename} ({type(exc).__name__})") from exc


def pending_bytes(repo: str, cache: str, *, files: tuple[str, ...] = (), revision=None,
                  existing: dict[str, Path] | None = None) -> int:
    # Check the sizes of loose shards against Hub metadata without fetching their contents.
    existing = existing or {}
    patterns = [*files, *existing] or CHECKPOINT_FILES
    items = snapshot_download(repo, cache_dir=cache, allow_patterns=patterns, revision=revision,
                              tqdm_class=DisabledTqdm, dry_run=True)
    if files:
        missing = set(files).difference(item.filename for item in items)
        if missing:
            raise ValueError(f"Missing GGUF shards on the Hub: {', '.join(sorted(missing))}")
    size = 0
    for item in items:
        path = existing.get(item.filename)
        if path and item.file_size and path.stat().st_size != item.file_size:
            raise ValueError(f"Unexpected size for GGUF shard {path}. Expected {item.file_size} bytes.")
        if not path and item.will_download:
            size += item.file_size or 0
    return size
