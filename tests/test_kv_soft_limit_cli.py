import subprocess
import sys

import pytest


@pytest.mark.parametrize("limit", ["0", "-1", "abc"])
def test_serve_rejects_invalid_soft_limit_before_loading_model(tmp_path, limit):
    result = subprocess.run(
        [
            sys.executable, "-m", "bigrabbit.cli", "serve",
            "--model", str(tmp_path), "--safety-config", "off",
            "--kv-placement", "kv-hybrid", "--kv-soft-limit", limit,
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    error = result.stderr.strip().splitlines()[-1]
    assert "--kv-soft-limit" in error
    assert "unrecognized arguments" not in error
