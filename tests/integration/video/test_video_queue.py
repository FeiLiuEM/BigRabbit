import json
import os
import select
import shutil
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack, closing, contextmanager
from http.client import HTTPConnection
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not (os.getenv("BR_WAN_MODEL") and os.getenv("BR_VIDEO_GPU")),
    reason="Requires BR_WAN_MODEL and BR_VIDEO_GPU",
)


@contextmanager
def video_server(model, stdout=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [
        sys.executable, "-m", "bigrabbit.cli", "serve", "--video", "--model", str(model),
        "--gpu", os.environ["BR_VIDEO_GPU"], "--port", str(port), "--max-pending", "2",
    ]
    with subprocess.Popen(
        command, stdout=stdout, stderr=subprocess.STDOUT, text=True, start_new_session=True
    ) as process:
        try:
            yield process, port
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)


def test_missing_wan_shard_fails_startup(tmp_path):
    model = Path(os.environ["BR_WAN_MODEL"]).resolve()
    index = model / "transformer" / "diffusion_pytorch_model.safetensors.index.json"
    shard = next(iter(json.loads(index.read_text())["weight_map"].values()))
    assert (index.parent / shard).is_file()
    broken = tmp_path / "Wan"
    shutil.copytree(model, broken, copy_function=os.symlink)
    (broken / "transformer" / shard).unlink()
    with video_server(broken, subprocess.PIPE) as (process, _):
        output, _ = process.communicate(timeout=120)
        assert process.returncode > 0 and shard in output, output


def test_queued_disconnect_frees_slot_while_first_request_runs():
    with video_server(os.environ["BR_WAN_MODEL"]) as (process, port), ExitStack() as stack:
        def wait_pending(expected):
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                assert process.poll() is None, "Video server exited"
                with closing(HTTPConnection("127.0.0.1", port, timeout=5)) as conn:
                    try:
                        conn.request("GET", "/health")
                        if json.load(conn.getresponse())["pending"] == expected:
                            return
                    except ConnectionRefusedError:
                        pass
                time.sleep(0.05)
            pytest.fail(f"Timed out waiting for pending={expected}")

        def submit(seed):
            conn = stack.enter_context(closing(HTTPConnection("127.0.0.1", port, timeout=120)))
            data = {
                "prompt": "Ripples on a blue lake.", "width": 64, "height": 64,
                "frames": 5, "steps": 2, "seed": seed,
            }
            conn.request("POST", "/v1/videos", json.dumps(data), {"Content-Type": "application/json"})
            return conn

        wait_pending(0)
        first = submit(42)
        wait_pending(1)
        queued = submit(43)
        wait_pending(2)
        queued.close()
        wait_pending(1)
        assert not select.select([first.sock], [], [], 0)[0], "First request already finished"
        replacement = submit(44)
        for conn in (first, replacement):
            response = conn.getresponse()
            assert response.status == 200 and response.headers.get_content_type() == "video/mp4"
            assert response.read()
        wait_pending(0)
