import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("limit", ["0", "-1"])
def test_nonpositive_request_limit(tmp_path, limit):
    result = subprocess.run(
        [
            sys.executable, "-m", "bigrabbit.cli", "serve",
            "--model-path", str(tmp_path / "missing.gguf"), "--max-running-requests", limit,
        ],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1"),
        capture_output=True, text=True, timeout=30,
    )
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "argument --max-running-requests: must be >= 1" in output, output
