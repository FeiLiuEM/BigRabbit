"""Compare offline Glimmer plans by Hub model ID and by local snapshot path."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", type=Path, help="local Glimmer checkpoint directory")
parser.add_argument("--draft", type=Path, required=True)
args = parser.parse_args()

repo = "meta-models/Muse-Glimmer-1.5-30B"
with TemporaryDirectory() as cache:
    hub = Path(cache) / ("models--" + repo.replace("/", "--"))
    snapshot = hub / "snapshots" / "local"
    snapshot.mkdir(parents=True)
    (hub / "refs").mkdir()
    (hub / "refs" / "main").write_text("local")
    draft = snapshot / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    draft.symlink_to(args.draft.resolve(strict=True))
    for source in args.model.iterdir():
        if source.name != draft.name:
            (snapshot / source.name).symlink_to(source.absolute())

    for model in (str(snapshot), repo):
        result = subprocess.run(
            [sys.executable, "-m", "bigrabbit.cli", "start", "--plan", "--model", model,
             "--model-dir", cache, "--safety-config", "off"],
            env=dict(os.environ, HF_HUB_OFFLINE="1"), text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        print(result.stdout)
        expected = f"DFlash2 {draft} · local"
        if result.returncode or expected not in " ".join(result.stdout.split()) or "unavailable offline" in result.stdout.lower():
            raise SystemExit(f"{model}: expected {expected}")
