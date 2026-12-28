"""Resolve offline Qwen4 GGUF shards and a local draft through Settings."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["HF_HUB_OFFLINE"] = "1"
from bigrabbit.cli.start.models import Settings

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model", type=Path, required=True, help="first of two sibling GGUF shards")
parser.add_argument("--draft", type=Path, required=True)
args = parser.parse_args()

first = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
second = first.replace("-00001-", "-00002-")
draft = "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"
files = [("a", first, args.model), ("b", second, args.model.with_name(second)), ("a", draft, args.draft)]
with TemporaryDirectory() as root:
    for folder, name, source in files:
        target = Path(root) / folder / "UD-Q4_K_XL" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(source.resolve(strict=True))

    settings = Settings(model="unsloth/Qwen4-35B-A3B-GGUF", gguf_file=f"UD-Q4_K_XL/{first}",
                        model_dir=root, safety_config="off")
    settings.validate()
    selected = Path(settings.model_path(local_only=False))
    if not selected.is_absolute() or selected.name != first:
        raise SystemExit(f"Expected absolute first-shard path, got {selected}")
    for _, name, source in files:
        path = selected.parent / name
        if not path.is_file() or not path.samefile(source):
            raise SystemExit(f"Expected {path} to point to {source}")
    print("Both GGUF shards and the matching local draft are available together")
