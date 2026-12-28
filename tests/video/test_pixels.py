"""Regression coverage for shared decoder pixel normalization."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("accelerate")
pytest.importorskip("diffusers")

from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import MiniMaxH3DecodeStep
from diffusers.modular_pipelines.modular_pipeline import PipelineState
from diffusers.video_processor import VideoProcessor

from bigrabbit.video.minimax_h3 import _decode_steps
from bigrabbit.video.pixels import normalize_rgb


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_normalize_storage_and_precision(dtype):
    video = torch.linspace(-2, 2, 180, dtype=dtype).view(2, 3, 5, 2, 3)
    original = video.clone()
    expected = (video * 0.5 + 0.5).clamp(0, 1)
    borrowed = normalize_rgb(video, scale=0.5, bias=0.5)
    assert torch.equal(video, original)
    assert torch.equal(borrowed, expected)
    assert borrowed.data_ptr() != video.data_ptr()

    owned = normalize_rgb(video, scale=0.5, bias=0.5, consume=True)
    assert owned.data_ptr() == video.data_ptr()
    assert owned.dtype == dtype and torch.equal(owned, expected)


def test_per_channel_cast_on_strided_video():
    video = torch.linspace(-3, 3, 180, dtype=torch.bfloat16).reshape(2, 3, 5, 2, 3).transpose(-1, -2)
    original = video.clone()
    scale = torch.tensor([0.1, 0.5, 0.9])
    bias = torch.tensor(0.25)
    expected = (video.float() * scale.view(1, 3, 1, 1, 1) + bias).clamp(0, 1)
    result = normalize_rgb(video, scale=scale, bias=bias, dtype=torch.float32, consume=True)
    assert result.dtype == torch.float32 and torch.equal(result, expected)
    assert torch.equal(video, original)


def test_overlapping_frames_are_copied():
    frame = torch.randn(1, 3, 1, 2, 4)
    original = frame.clone()
    video = frame.expand(-1, -1, 5, -1, -1)
    result = normalize_rgb(video, scale=2.0, bias=-0.1, consume=True)
    assert torch.equal(frame, original)
    assert torch.equal(result, (video * 2.0 - 0.1).clamp(0, 1))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_wan_writer_input(monkeypatch, tmp_path, dtype):
    from diffusers import AutoencoderKLWan
    from bigrabbit.video import VideoRequest, Wan

    video = torch.randn(1, 3, 5, 4, 6, dtype=dtype)
    expected = VideoProcessor(vae_scale_factor=8).postprocess_video(video)[0]
    vae = SimpleNamespace(config=SimpleNamespace(z_dim=1, latents_mean=[0.0], latents_std=[1.0]),
                          to=lambda device: vae, enable_tiling=lambda: None,
                          decode=lambda *args, **kwargs: (video.clone(),))
    monkeypatch.setattr(AutoencoderKLWan, "from_pretrained", lambda *args, **kwargs: vae)
    request = VideoRequest(tmp_path, "test", tmp_path / "video.webm", 42, 2)
    pipe = Wan(request, SimpleNamespace(device="cpu"))
    written = []
    pipe.write = written.append
    pipe.decode(torch.zeros(1, 1, 2, 1, 1))
    np.testing.assert_array_equal(written[0], expected)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_h3_decode_matches_diffusers(dtype):
    def decode(latents, return_dict):
        return (latents.to(dtype),)

    config = SimpleNamespace(latents_mean=[0.2, -0.1, 0.0], latents_std=[0.5, 1.0, 1.5])
    components = SimpleNamespace(
        vae=SimpleNamespace(config=config, decode=decode), _execution_device="cpu",
        video_processor=VideoProcessor(vae_scale_factor=16, do_normalize=False),
        pixel_mean=[0.485, 0.456, 0.406], pixel_std=[0.229, 0.224, 0.225],
    )
    reference = MiniMaxH3DecodeStep().sub_blocks
    actual = _decode_steps().sub_blocks
    assert type(actual["audio"]) is type(reference["audio"])

    def run(blocks, latents):
        state = PipelineState(values=dict(latents=latents, output_type="np"))
        return blocks["video"](components, state)[1].get("videos")

    for frames in (5, 7):
        latents = torch.randn(1, 3, frames, 4, 6) * 3
        np.testing.assert_array_equal(run(actual, latents), run(reference, latents))
