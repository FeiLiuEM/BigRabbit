"""Options for drafting that br serve refuses."""

import os
import subprocess

import pytest
from muse_api import need, serve
from test_muse_dflash import DFLASH

PAIR = "--speculative-draft-model-path needs --speculative-method dflash, and --speculative-method dflash needs --speculative-draft-model-path"
ERRORS = {
    "draft without method": (PAIR, DFLASH[2:]),
    "method without draft": (PAIR, DFLASH[:2]),
    "16 drafts": ("DFlash requires 1..15 draft tokens", [*DFLASH, "--speculative-num-steps", "16"]),
    "missing file": ("a GGUF file or a downloadable Hugging Face model", [*DFLASH[:3], "/nowhere/draft.gguf"]),
    "target as draft": ("is not a DFlash drafter: its GGUF architecture is 'muse-glimmer'", [*DFLASH[:3], os.environ.get("BR_MUSE_MODEL", "")]),
    **{f"limit {n}, {name}": ("--speculative-max-requests must be >= 1", [*draft, "--speculative-max-requests", n])
       for n in ("0", "-1") for name, draft in (("draft", DFLASH), ("no draft", []))},
    "fixed without drafts": ("--dflash-control fixed requires --speculative-method dflash", ["--dflash-control", "fixed"]),
}


@pytest.mark.parametrize("name", ERRORS)
def test_refused_at_start(name):
    need("BR_MUSE_MODEL", "BR_MUSE_DRAFT")
    text, flags = ERRORS[name]
    env = os.environ.copy()
    env.pop("BIGRABBIT_EXPERIMENTAL", None)
    done = subprocess.run(serve(flags)[1], env=env, capture_output=True, text=True, timeout=300, check=False)
    output = " ".join((done.stdout + done.stderr).split())
    assert done.returncode and text in output, output[-1500:]
