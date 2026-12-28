import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from bigrabbit.server.video import create_app

URL = "/v1/video-jobs"


def wait(client, path, status):
    for _ in range(500):
        data = client.get(path).json()
        if data["status"] == status:
            return data
    pytest.fail(str(data))


class Session:
    defaults = 128, 128, 9, 16

    def __init__(self):
        self.implementation = self

    def shutdown(self):
        pass

    def validate_shape(self, *args):
        pass

    def generate(self, output, prompt, control, **kwargs):
        if control.checkpoint:
            assert control.checkpoint.prompt == prompt
            assert control.checkpoint.step == control.submitted
            control.checkpoint = None
        if prompt == "live" and not control.submitted:
            assert control.pause.wait(5)
            control.submitted = 1
        elif control.stop_after:
            control.submitted = control.stop_after
        else:
            output.write_bytes(prompt.encode())
            return dict(forward_ms=[], start=control.submitted)
        control.checkpoint = SimpleNamespace(step=control.submitted, size=64, prompt=prompt)
        return {}


def test_pause_modes_and_worker_reuse():
    with TestClient(create_app(Session)) as client:
        def start(prompt, **params):
            response = client.post(URL, json=dict(prompt=prompt, **params))
            return URL + "/" + response.json()["id"]

        assert client.post(URL, json=dict(prompt="a", steps=5, stop_after=5)).status_code == 422
        a = start("live", stop_after=3)
        wait(client, a, "running")
        assert client.post(a + "/pause").status_code == 200
        assert wait(client, a, "paused")["paused_at"] == 1
        b = start("other")
        wait(client, b, "completed")
        assert client.post(a + "/resume").status_code == 200
        assert wait(client, a, "paused")["paused_at"] == 3
        assert client.post(a + "/resume").status_code == 200
        wait(client, a, "completed")
        assert client.get(a + "/content").content == b"live"
        assert client.post(b + "/pause").status_code == 409


def test_repeated_downloads_reuse_final_dispatch_metrics(monkeypatch):
    from bigrabbit.server import video

    dumps = Mock(wraps=json.dumps)
    monkeypatch.setattr(video, "json", SimpleNamespace(dumps=dumps))
    with TestClient(create_app(Session)) as client:
        body = dict(prompt="movie", stop_after=2, output_format="webm")
        path = URL + "/" + client.post(URL, json=body).json()["id"]
        wait(client, path, "paused")
        dumps.assert_not_called()
        assert client.post(path + "/resume").status_code == 200
        wait(client, path, "completed")
        dumps.assert_called_once()
        for _ in range(2):
            response = client.get(path + "/content")
            assert response.content == b"movie"
            assert response.headers["content-type"] == "video/webm"
            assert response.headers["X-BigRabbit-Metrics"] == '{"start":2}'
        dumps.assert_called_once()


def test_checkpoint_capacity_and_cancel():
    with TestClient(create_app(Session)) as client:
        body = dict(prompt="a", stop_after=2)
        for _ in range(8):
            path = URL + "/" + client.post(URL, json=body).json()["id"]
            assert wait(client, path, "paused")["checkpoint_bytes"] == 64
        assert client.post(URL, json=body).status_code == 429
        assert client.delete(path).json()["checkpoint_bytes"] == 0
        assert client.post(URL, json=body).status_code == 202


@pytest.mark.parametrize("k", [1, 3, 6])
def test_unipc_restore(k):
    torch = pytest.importorskip("torch")
    pytest.importorskip("accelerate")
    diffusers = pytest.importorskip("diffusers")
    from bigrabbit.video.checkpoint import Checkpoint
    from bigrabbit.video.wan import Wan

    def solver():
        return diffusers.UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True)

    original = solver()
    original.set_timesteps(7)
    original.set_begin_index(0)
    x = torch.randn(1, 16, 3, 4, 4)
    for t in original.timesteps[:k]:
        x = original.step(x.sin(), t, x).prev_sample
    payload = Wan.checkpoint_state(x, (x, x), original)
    with pytest.raises(ValueError, match="reserved"):
        Checkpoint.capture(k, payload, 1)
    checkpoint = Checkpoint.capture(k, payload, 1 << 20)
    state = checkpoint.restore("cpu")
    resumed = Wan.resume_scheduler(k, state["history"]).from_config(original.config)
    resumed.set_timesteps(7)
    remaining = resumed.timesteps
    resumed.set_begin_index(0)
    assert len(remaining) == 7 - k
    y = state["latents"]
    assert x.data_ptr() != y.data_ptr()
    for t in remaining:
        x = original.step(x.sin(), t, x).prev_sample
        y = resumed.step(y.sin(), t, y).prev_sample
        assert torch.equal(x, y)
