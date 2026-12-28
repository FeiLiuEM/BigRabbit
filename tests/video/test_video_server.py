import json
import threading
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient
import pytest

from bigrabbit.server.video import create_app


class FakeSession:
    defaults = (128, 128, 9, 16)

    def __init__(self):
        self.implementation = self.worker = self
        self.thread = threading.get_ident()
        self.outputs = []
        self.closed = False
        self.started = threading.Event()
        self.release = threading.Event()

    def validate_shape(self, width, height, frames):
        if width % 16:
            raise ValueError("invalid width")

    def generate(self, output, prompt, **kwargs):
        assert threading.get_ident() == self.thread
        self.outputs.append(output)
        if prompt == "wait":
            self.started.set()
            assert self.release.wait(10)
        if prompt == "fail":
            raise RuntimeError("private details")
        output.write_bytes(prompt.encode())
        return dict(forward_ms=[5, 2, 4])

    def shutdown(self):
        assert threading.get_ident() == self.thread
        self.closed = True


@pytest.mark.parametrize("params", [
    {"prompt": " "}, {"output": "/tmp/clip.mp4"}, {"model": "foo"}, {"steps": 1},
    {"width": 32}, {"frames": 0}, {"width": 31, "height": 32}, {"seed": 2**64},
])
def test_validation(params):
    app = create_app(FakeSession)
    with TestClient(app) as client:
        assert client.post("/v1/videos", json={"prompt": "ok", **params}).status_code == 422
        assert not app.state.session.outputs


def test_queue_and_shutdown():
    app = create_app(FakeSession, max_pending=1)
    with TestClient(app) as client, ThreadPoolExecutor(1) as pool:
        session = app.state.session
        future = pool.submit(client.post, "/v1/videos", json={"prompt": "wait"})
        try:
            assert session.started.wait(10)
            assert client.get("/health").json() == {"pending": 1}
            for url in ("/v1/videos", "/v1/video-jobs"):
                invalid = client.post(url, json={"prompt": "bad", "width": 31, "height": 32})
                assert invalid.status_code == 422
                assert invalid.json()["detail"] == "invalid width"
                assert client.post(url, json={"prompt": "busy"}).status_code == 429
            assert client.get("/v1/video-jobs").json() == []
        finally:
            session.release.set()
        assert future.result().content == b"wait"
        error = client.post("/v1/videos", json={"prompt": "fail"})
        assert error.status_code == 500 and "private" not in error.text
        response = client.post("/v1/videos", json={"prompt": "again"})
        assert response.content == b"again"
        assert response.headers["content-type"] == "video/mp4"
        assert json.loads(response.headers["X-BigRabbit-Metrics"])["steady_forward_ms"] == 3
    assert session.closed
    assert len(set(session.outputs)) == 3
    assert all(not path.parent.exists() for path in session.outputs)


@pytest.mark.parametrize("options, expected", [
    ({}, True), ({"compile_mode": "static"}, True), ({"compile_mode": "auto"}, True),
    ({"compile_dit": False}, False),
])
def test_session_clears_failed_request(monkeypatch, tmp_path, options, expected):
    pytest.importorskip("diffusers")
    pytest.importorskip("accelerate")
    from contextlib import nullcontext
    from bigrabbit.scheduler import video

    calls = []

    class Worker:
        def __init__(self, config, build):
            self.flow = build(config, self)

        def execution_stream(self):
            return nullcontext()

        def drain(self):
            calls.append("drain")

        def shutdown(self):
            self.drain()
            self.flow.shutdown()

    class Pipeline:
        def __init__(self, request, worker):
            assert request.compile_dit is expected
            assert request.compile_mode == options.get("compile_mode", "dynamic")
            self.request = request
            self.metrics = {}

        def generate(self):
            assert self.cache.transformer is None
            assert self.cache.graphs.entries == []
            self.cache.transformer = object()
            self.cache.graphs.entries.append(object())
            if self.request.prompt == "fail":
                raise RuntimeError("failure")

        def shutdown(self):
            calls.append("unbind")

    monkeypatch.setattr(video, "Worker", Worker)
    monkeypatch.setattr(video, "select", lambda model: Pipeline)
    session = video.VideoSession(tmp_path, "streamed-graph", 1, **options)
    with pytest.raises(RuntimeError, match="failure"):
        session.generate(tmp_path / "out.mp4", prompt="fail", seed=0, steps=3)
    assert calls[:2] == ["drain", "unbind"]
    assert session.generate(tmp_path / "out.mp4", prompt="ok", seed=1, steps=3)["graph_cache_entries"] == 1
    session.shutdown()
    assert session.worker.flow.transformer is None
    assert not session.worker.flow.graphs.entries


def test_webm_response_and_server_only_options():
    app = create_app(FakeSession)
    with TestClient(app) as client:
        for field, value in (("output_format", "avi"), ("noise_file", "/tmp/input.npz"),
                             ("validate_schedule", "/tmp/sigmas.npz"), ("vae_dtype", "fp32"),
                             ("disable_tf32", True), ("compile_dit", False), ("compile_mode", "auto")):
            assert client.post("/v1/videos", json={"prompt": "rain", field: value}).status_code == 422
        assert not app.state.session.outputs
        response = client.post("/v1/videos", json={"prompt": "rain", "output_format": "webm"})
        assert response.status_code == 200
        assert response.headers["content-type"] == "video/webm"
        assert app.state.session.outputs[0].suffix == ".webm"


@pytest.mark.parametrize("mode", ["dynamic", "static", "auto"])
def test_server_compile_mode(tmp_path, monkeypatch, mode):
    pytest.importorskip("diffusers")
    pytest.importorskip("accelerate")
    import uvicorn
    from bigrabbit.scheduler import video
    from bigrabbit.server import video as server

    monkeypatch.setattr(server, "video_available", lambda prog: True)
    monkeypatch.setattr(server, "create_app", lambda factory, max_pending, **kwargs: factory())
    monkeypatch.setattr(video, "VideoSession", lambda *args, **kwargs: kwargs)
    options = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: options.update(app))
    assert server.main(["--model", str(tmp_path), "--compile-mode", mode]) == 0
    assert options["compile_dit"] and options["compile_mode"] == mode


def test_live_preview_does_not_block_or_cross_requests(tmp_path):
    pytest.importorskip("accelerate")
    decoder = tmp_path / "decoder"
    decoder.touch()

    class Publishing(FakeSession):
        def generate(self, output, prompt, preview=None, **kwargs):
            if preview:
                preview.publish(1, b"first")
                preview.publish(2, prompt.encode())
            return super().generate(output, prompt, **kwargs)

    url = "/v1/videos"
    token = "a" * 32
    path = f"{url}/{token}/preview"
    params = {"prompt": "wait", "preview_id": token}
    with TestClient(create_app(Publishing)) as client:
        assert client.post(url, json=params).status_code == 422
    app = create_app(Publishing, preview_decoder=decoder)
    with TestClient(app) as client, ThreadPoolExecutor(2) as pool:
        assert client.get(path).status_code == 404
        assert client.post(url, json={"prompt": "ok", "preview_every": 2}).status_code == 422
        first = pool.submit(client.post, url, json=params)
        session = app.state.session
        try:
            assert session.started.wait(10)
            assert client.post(url, json=params).status_code == 409
            other = "b" * 32
            second = pool.submit(client.post, url, json={"prompt": "two", "preview_id": other})
            for _ in range(100):
                if client.get("/health").json()["pending"] == 2:
                    break
            assert client.get(f"{url}/{other}/preview").status_code == 202
            retry = {"prompt": "retry", "preview_id": "d" * 32}
            assert client.post(url, json=retry).status_code == 429
            assert client.get(f"{url}/{retry['preview_id']}/preview").status_code == 404
            live = client.get(path)
            assert live.content == b"wait"
            assert live.headers["X-Preview-Step"] == "2"
            assert live.headers["Cache-Control"] == "no-store"
        finally:
            session.release.set()
        assert first.result().content == b"wait"
        assert second.result().content == b"two"
        assert client.post(url, json=retry).content == b"retry"
        assert client.get(path).content == b"wait"
        assert client.get(f"{url}/{other}/preview").content == b"two"
        bad = "c" * 32
        assert client.post(url, json={"prompt": "fail", "preview_id": bad}).status_code == 500
        assert client.get(f"{url}/{bad}/preview").status_code == 404


def test_job_controls():
    class Session(FakeSession):
        def generate(self, output, prompt, **kwargs):
            order.append(prompt)
            return super().generate(output, prompt, **kwargs)

    order = []
    app = create_app(Session, max_pending=4)
    url = "/v1/video-jobs"
    with TestClient(app) as client:
        def submit(prompt):
            return url + "/" + client.post(url, json={"prompt": prompt}).json()["id"]

        active = submit("wait")
        session = app.state.session
        try:
            assert session.started.wait(5)
            slow, fast, skip = map(submit, ("slow", "fast", "skip"))
            assert client.post(url, json={"prompt": "busy"}).status_code == 429
            assert client.patch(fast, json={"priority": 1}).status_code == 200
            assert client.patch(active, json={"priority": 1}).status_code == 409
            assert client.delete(skip).json()["status"] == "cancelled"
            assert client.delete(active).json()["status"] == "cancelling"
        finally:
            session.release.set()
        for _ in range(200):
            if client.get(slow).json()["status"] == "completed":
                break
        assert order == ["wait", "fast", "slow"]
        assert client.get(active + "/content").status_code == 409
        assert client.delete(active).json()["status"] == "cancelled"
        assert client.get(fast + "/content").content == b"fast"
        assert client.get(slow + "/content").content == b"slow"
        assert client.get(url + "/missing").status_code == 404


def test_stop_drains_once_without_stage_failure(monkeypatch):
    pytest.importorskip("accelerate")
    from types import SimpleNamespace

    from bigrabbit.scheduler.video_jobs import Control
    from bigrabbit.video import pipeline

    flow = object.__new__(pipeline.VideoPipeline)
    calls = []
    flow.metrics = {}
    flow.control = Control()
    flow.worker = SimpleNamespace(drain=lambda: calls.append("drain"))
    flow.shutdown = lambda: calls.append("shutdown")
    for fn in ("reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(pipeline.torch.cuda, fn, lambda: 0)

    def sample():
        flow.control.cancel.set()
        flow.after_update()
        pytest.fail("continued after cancellation")

    assert flow.stage("denoise", sample) is None
    assert flow.control.submitted == 1
    assert flow.stage("decode", lambda: pytest.fail("decoded")) is None
    assert calls == ["drain", "shutdown"]
    assert "failed_stage" not in flow.metrics


def test_h3_control_after_pipeline_initialization():
    pytest.importorskip("accelerate")
    pytest.importorskip("diffusers")
    from pathlib import Path

    import torch
    from diffusers import MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel
    from bigrabbit.scheduler.video_jobs import Control
    from bigrabbit.video import MiniMaxH3, VideoRequest
    from bigrabbit.video.pipeline import _StopSampling

    calls = []

    class TinyTransformer(MiniMaxH3Transformer3DModel):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.register_to_config(patch_size=(1, 2, 2))
            self.marker = torch.nn.Parameter(torch.ones(1))

        def forward(self, hidden_states, audio_hidden_states, **kwargs):
            calls.append(1)
            return hidden_states.sin(), audio_hidden_states.cos()

    request = VideoRequest(Path("."), "a", Path("a.mp4"), 42, 5, 64, 32, 124)
    flow = MiniMaxH3(request, None)
    flow.control = Control()
    prompt = torch.ones(1, 2, 5120)
    pipe = flow._denoise_steps(prompt).init_pipeline()
    pipe.update_components(transformer=TinyTransformer(), scheduler=MiniMaxH3Scheduler(shift=12),
                           audio_scheduler=MiniMaxH3Scheduler(shift=3))
    flow.control.cancel.set()
    with pytest.raises(_StopSampling):
        pipe(prompt_embeds=prompt, text_token_tags=torch.ones(2, dtype=torch.long),
             height=32, width=64, num_frames=124, num_inference_steps=5,
             generator=torch.Generator().manual_seed(1), output=["latents", "audio_latents"])
    assert len(calls) == flow.control.submitted == 1
    assert pipe.scheduler.step_index == pipe.audio_scheduler.step_index == 1
