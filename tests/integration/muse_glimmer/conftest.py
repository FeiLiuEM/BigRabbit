"""One server per test file, started with the file's FLAGS and, if it has any, its ENV. NEEDS names further files it needs."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "static_images"))

from muse_api import Server, need, serve


@pytest.fixture(scope="module")
def server(request, tmp_path_factory):
    need("BR_MUSE_MODEL", *getattr(request.module, "NEEDS", ()))
    (url, command), log = serve(request.module.FLAGS), tmp_path_factory.mktemp("server") / "serve.log"
    with log.open("w") as out:
        process = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, env=os.environ | getattr(request.module, "ENV", {}))
    try:
        end = time.monotonic() + 1200
        while not healthy(url):
            assert process.poll() is None and time.monotonic() < end, f"the server did not start:\n{log.read_text()[-3000:]}"
            time.sleep(1)
        yield Server(url)
    finally:
        process.terminate()
        process.wait(120)


def healthy(url):
    try:
        return requests.get(url + "/health", timeout=5).json()["status"] == "ok"
    except requests.ConnectionError:
        return False
