"""Preview isolation, clean predictions, playback and CUDA ownership."""

import io
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("accelerate")
pytest.importorskip("diffusers")

from bigrabbit.video import MiniMaxH3, Preview, VideoRequest, Wan, preview


class Capture:
    def submit(self, sample, write):
        self.tensor = torch.empty_like(sample)
        write(self.tensor)


def test_h3_prediction_precedes_overwrite(tmp_path, monkeypatch):
    from diffusers import MiniMaxH3Scheduler

    request = VideoRequest(tmp_path, "rain", tmp_path / "out.mp4", 42, 4, 64, 32, 124)
    flow = MiniMaxH3(request, None)
    scheduler = MiniMaxH3Scheduler(shift=12)
    scheduler.set_timesteps(4)
    step = scheduler.step
    assert flow.scheduler(scheduler).step == step
    assert flow.preview_pool is flow.preview_run is None

    path = tmp_path / "decoder"
    path.touch()
    config = Preview(path, lambda *_: None)
    flow = MiniMaxH3(VideoRequest(tmp_path, "rain", request.output, 42, 4, 64, 32, 124, preview=config), None)
    flow.preview_pool = SimpleNamespace(key=(path, 16))
    capture = Capture()
    monkeypatch.setattr(preview.PreviewRun, "submit", lambda _, x, write: capture.submit(x, write))
    assert flow.scheduler(scheduler, "audio").step == step
    x = torch.randn(74, 96)
    v = torch.randn_like(x)
    reference = MiniMaxH3Scheduler(shift=12)
    reference.set_timesteps(4)
    flow.scheduler(scheduler)
    for t in scheduler.timesteps:
        expected = x + (1 - t) * v
        result = reference.step(v, t, x, return_dict=False)[0]
        x[:] = scheduler.step(v, t, x, return_dict=False)[0]
        assert torch.equal(x, result)
        assert torch.equal(capture.tensor, expected)
        unpacked = flow.preview_unpack()(capture.tensor)
        assert unpacked.shape == (37, 24, 2, 4)
        assert torch.equal(unpacked[0, :, :, 2:], expected[1].view(24, 2, 2))


def test_wan_copies_clean_history():
    scheduler = SimpleNamespace(predict_x0=True, model_outputs=[torch.randn(1, 16, 5, 4, 8)])
    run = Capture()
    Wan.preview_observer(scheduler, run)(None, None, None)
    x = scheduler.model_outputs[-1]
    assert torch.equal(x, run.tensor) and x.data_ptr() != run.tensor.data_ptr()
    assert Wan.preview_unpack()(run.tensor).shape == (5, 16, 4, 8)
    scheduler.predict_x0 = False
    with pytest.raises(ValueError, match="UniPC"):
        Wan.preview_observer(scheduler, run)


def test_latest_mp4(tmp_path):
    av = pytest.importorskip("av")
    path = tmp_path / "preview.mp4"
    publish = preview.latest_file(path)
    publish(1, b"old")

    class Decoder:
        def frames(self, latents, trim_interval):
            assert latents.shape == (3, 16, 32, 56)
            for n in (5, 4):
                yield np.zeros((n, 64, 112, 3), dtype=np.uint8)

    data = preview.encode(Decoder(), torch.zeros(3, 16, 64, 112), 16, None)
    publish(2, data)
    assert path.read_bytes() == data
    assert list(tmp_path.iterdir()) == [path]
    with av.open(io.BytesIO(data)) as stream:
        assert not stream.streams.audio
        assert stream.streams.video[0].average_rate == 16
        assert len(list(stream.decode(video=0))) == 9


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_buffer_fences_and_backpressure(tmp_path, monkeypatch):
    seen = []
    release = Event()

    def encode(_, latents, *args):
        assert release.wait(10)
        return latents.numpy().tobytes()

    monkeypatch.setattr(preview, "encode", encode)
    path = tmp_path / "decoder"
    path.touch()
    config = Preview(path, lambda step, data: seen.append((step, data)), buffer_mib=1)
    pool = preview.PreviewPool(config, "cuda", lambda *a, **kw: None)
    ptr = pool.stage.data_ptr()

    def request(config):
        return preview.PreviewRun(pool, config, lambda x: x, 16, None, {})

    try:
        run = request(config)
        with torch.cuda.stream(pool.copy):
            torch.cuda._sleep(2_000_000)
        for i in range(1, 6):
            x = torch.full((64, i), float(i), device="cuda")
            run.submit(x, lambda dst, src=x: dst.copy_(src))
            x.zero_()
        assert run.stats["skipped"] == 3
        release.set()
        run.finish()
        assert seen == [(i, np.full((64, i), i, np.float32).tobytes()) for i in (1, 2)]
        run = request(Preview(path, config.publish, every=2, buffer_mib=1))
        run.submit(x, lambda dst: pytest.fail())
        run.submit(x, lambda dst: dst.fill_(7))
        run.finish()
        assert seen[-1] == (2, np.full((64, 5), 7, np.float32).tobytes())
        assert ptr == pool.stage.data_ptr()
        run = request(config)
        run.submit(torch.empty(262145), lambda dst: pytest.fail())
        assert "exceeds" in run.stats["error"]

        def fail(*args):
            raise OSError("sink closed")

        run = request(Preview(path, fail, buffer_mib=1))
        run.submit(x, lambda dst: dst.zero_())
        run.finish()
        assert run.stats["error"] == "OSError"
    finally:
        release.set()
        pool.close()


def test_cli_preview_opt_in(tmp_path, monkeypatch):
    from bigrabbit.cli import video
    from bigrabbit.scheduler import video as scheduler

    calls = []
    monkeypatch.setattr(scheduler, "generate", calls.append)
    monkeypatch.setattr(video, "configure_video", lambda ns: {})
    monkeypatch.setattr(video, "video_available", lambda _: True)
    final = tmp_path / "final.mp4"
    path = tmp_path / "decoder"
    path.touch()
    args = ["--model", str(tmp_path), "--prompt", "rain", "--output", str(final)]
    video.main(args)
    assert calls.pop().preview is None
    args += ["--preview-decoder", str(path), "--preview-every", "2"]
    for extra in ([], ["--preview", str(final)], ["--preview", str(tmp_path / "bad.webm")]):
        with pytest.raises(SystemExit):
            video.main(args + extra)
    video.main(args + ["--preview", str(tmp_path / "live.mp4")])
    assert calls.pop().preview.every == 2


def test_bad_decoder_keeps_generation_available(tmp_path):
    path = tmp_path / "broken.pth"
    path.write_bytes(b"invalid")
    req = VideoRequest(tmp_path, "rain", tmp_path / "out.mp4", 42, 4, preview=Preview(path, lambda *_: None))
    flow = Wan(req, SimpleNamespace(device="cpu"))
    scheduler = SimpleNamespace(step=lambda: 42)
    assert flow.scheduler(scheduler).step() == 42
    assert "decoder" in flow.metrics["preview"]["error"]
    assert flow.preview_pool is None
