"""Exercise the real copy engine and full-forward capture with small deterministic weights."""

import pytest
import torch
from torch import nn

pytestmark = pytest.mark.slow
MODES = ["resident-eager", "resident-graph", "streamed-sync", "streamed-eager", "streamed-cyclic", "streamed-disk", "streamed-graph"]


class Tiny(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(16, 16, bias=False) for _ in range(count)])

    def forward(self, hidden_states, timestep, encoder_hidden_states):
        x = hidden_states + timestep + encoder_hidden_states
        for block in self.blocks:
            x = block(x)
        return x, x * 2


@pytest.mark.parametrize("count", [3, 4])
@pytest.mark.parametrize("mode", MODES)
@torch.inference_mode()
def test_changing_inputs(tmp_path, mode, count):
    from safetensors.torch import save_file

    from bigrabbit.video.execution import ForwardRunner
    from bigrabbit.video.weights import load

    torch.manual_seed(77)
    ref = Tiny(count).bfloat16().cuda()
    save_file(ref.state_dict(), tmp_path / "model.safetensors")
    with torch.device("meta"):
        model = Tiny(count)
    model._keep_in_fp32_modules = []
    device = torch.device("cuda")
    stream = load(model, "blocks", tmp_path, device, mode=mode)
    metrics = dict(execution=mode, forwards=0)
    runner = ForwardRunner(model, stream, metrics)
    snapshots = []
    for i in range(101):
        x = torch.randn(2, 16, device=device, dtype=torch.bfloat16)
        t = x.new_tensor([i / 100])
        context = torch.randn_like(x)
        pred = model(x, t, encoder_hidden_states=context)
        if i == 0:
            first, expected = pred, ref(x, t, context)
        torch.testing.assert_close(pred, ref(x, t, context), rtol=0, atol=0)
        if i in (5, 100):
            snapshots.append(torch.cuda.memory_allocated())
    torch.testing.assert_close(first, expected, rtol=0, atol=0)
    assert "fallback" not in metrics, metrics
    assert snapshots[1] <= snapshots[0], snapshots
    if mode.endswith("-graph"):
        model(x[:1], t, encoder_hidden_states=context[:1])
        assert "fallback" in metrics
    torch.cuda.synchronize()
    runner.close()
    assert len(metrics["forward_ms"]) == metrics["forwards"]


@torch.inference_mode()
def test_failed_capture_recovers_eager(tmp_path):
    from safetensors.torch import save_file

    from bigrabbit.video.execution import ForwardRunner
    from bigrabbit.video.weights import load

    class RaisesDuringCapture(Tiny):
        def forward(self, x):
            x = self.blocks[0](x)
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("intentional partial forward")
            return (self.blocks[1](x),)

    ref = RaisesDuringCapture(2).cuda().bfloat16()
    save_file(ref.state_dict(), tmp_path / "model.safetensors")
    with torch.device("meta"):
        model = RaisesDuringCapture(2)
    model._keep_in_fp32_modules = []
    stream = load(model, "blocks", tmp_path, torch.device("cuda"), mode="streamed-graph")
    metrics = {"execution": "streamed-graph", "forwards": 0}
    runner = ForwardRunner(model, stream, metrics)
    for _ in range(2):
        x = torch.randn(4, 16, device="cuda", dtype=torch.bfloat16)
        torch.testing.assert_close(model(x), ref(x), atol=0, rtol=0)
    torch.cuda.synchronize()
    runner.close()
    assert metrics["execution"] == "streamed-cyclic"
    assert metrics["fallback"]


@pytest.mark.parametrize("compile_blocks", [False, True])
@torch.inference_mode()
def test_persistent_replay_and_eviction(tmp_path, compile_blocks):
    import gc
    from safetensors.torch import save_file

    from bigrabbit.video.execution import ForwardRunner, GraphCache
    from bigrabbit.video.weights import load

    # Collect cycles left by earlier tests so CUDA resources aren't freed during graph capture.
    gc.collect()
    ref = Tiny(4).bfloat16().cuda()
    save_file(ref.state_dict(), tmp_path / "model.safetensors")
    with torch.device("meta"):
        model = Tiny(4)
    model._keep_in_fp32_modules = []
    stream = load(model, "blocks", tmp_path, torch.device("cuda"), mode="streamed-graph",
                  compile_blocks=compile_blocks)
    cache = GraphCache(2)
    # Revisit A before C. B must be evicted even with the same spatial dimensions.
    for n, hit, evict in [(2, False, False), (2, True, False), (3, False, False),
                          (2, True, False), (4, False, True), (3, False, True)]:
        metrics = dict(execution="streamed-graph", forwards=0, width=96, height=96, frames=9)
        runner = ForwardRunner(model, stream, metrics, cache=cache, recapture_after_first=True)
        for i in range(4):
            x = torch.randn(n, 16, device="cuda", dtype=torch.bfloat16)
            t = torch.randn(1 if i == 0 else n, 1, device="cuda", dtype=x.dtype)
            context = torch.randn_like(x)
            torch.testing.assert_close(model(x, t, context), ref(x, t, context), atol=0, rtol=0)
        runner.close()
        assert metrics.get("graph_cache_hit", False) == hit
        assert metrics.get("graph_captures", 0) == int(not hit)
        assert metrics.get("graph_evictions", 0) == int(evict)
        assert metrics["graph_replays"] == 3
        assert len(cache.entries) <= 2


@torch.inference_mode()
def test_disk_rebind_and_read_failure(tmp_path, monkeypatch):
    monkeypatch.delenv("BR_VIDEO_CACHE_MIB", raising=False)
    from safetensors.torch import save_file
    from bigrabbit.video.weights import bind_slots, load

    ref = Tiny(4).bfloat16().cuda()
    file = tmp_path / "weights.safetensors"
    save_file(ref.state_dict(), file)
    with torch.device("meta"):
        model = Tiny(4)
    model._keep_in_fp32_modules = []
    stream = load(model, "blocks", tmp_path, torch.device("cuda"), mode="streamed-disk", compile_blocks=True)
    assert stream.transfer_bytes == 2 * stream.device_bytes
    assert stream.host_bytes == stream.device_bytes + 2 * 8192
    x = torch.randn(2, 16, device="cuda", dtype=torch.bfloat16)
    for _ in range(2):
        torch.testing.assert_close(model(x, x, x), ref(x, x, x), atol=0, rtol=0)
        bind_slots(model, stream, parked=True)
        assert all(p.device.type == "cpu" for p in model.parameters())
        bind_slots(model, stream, parked=False)
    file.unlink()
    with pytest.raises(FileNotFoundError):
        model(x, x, x)
    assert stream.pool is None
    save_file(ref.state_dict(), file)
    torch.testing.assert_close(model(x, x, x), ref(x, x, x), atol=0, rtol=0)
    stream.reset()


class _CacheStack(nn.Module):
    _keep_in_fp32_modules = []
    _keep_in_fp32_modules_strict = []

    def __init__(self, device):
        super().__init__()
        self.blocks = nn.ModuleList(
            nn.Sequential(*(nn.Linear(1024, 1024, bias=False, device=device) for _ in range(2)))
            for _ in range(3)
        )

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


def _cache_checkpoint(folder, prefix=""):
    from safetensors.torch import save_file

    ref = _CacheStack("cpu")
    for name, weight in ref.state_dict().items():
        save_file({prefix + name: weight}, str(folder / f"{name}.safetensors"))
    return ref.to("cuda", torch.bfloat16)


def _load_cache_stack(folder, prefix="", text_encoder=False):
    from bigrabbit.video.weights import load

    model = _CacheStack("meta")
    stream = load(
        model, "blocks", folder, torch.device("cuda"), prefix, mode="streamed-disk", text_encoder=text_encoder,
    )
    return model, stream


@pytest.mark.parametrize("budget,prefix,text_encoder,cached", [
    (0, "", False, 0), (1, "", False, 1), (2, "", False, 2), (4, "", False, 4),
    (12, "", False, 12), (16, "", False, 12), (16, "text.", True, 0),
])
@torch.inference_mode()
def test_video_cache_budget(tmp_path, monkeypatch, budget, prefix, text_encoder, cached):
    from bigrabbit.video.weights import bind_slots

    mib = 1024**2
    ref = _cache_checkpoint(tmp_path, prefix)
    monkeypatch.delenv("BR_VIDEO_CACHE_MIB", raising=False)
    base, baseline = _load_cache_stack(tmp_path, prefix, text_encoder)
    base(torch.zeros(1, 1024, device="cuda", dtype=torch.bfloat16))

    monkeypatch.setenv("BR_VIDEO_CACHE_MIB", str(budget))
    model, stream = _load_cache_stack(tmp_path, prefix, text_encoder)
    for batch in (1, 5, 2):
        x = torch.randn(batch, 1024, device="cuda", dtype=torch.bfloat16)
        assert torch.equal(model(x), ref(x))
        assert stream.host_bytes == baseline.host_bytes + cached * mib
        assert stream.device_bytes == baseline.device_bytes
        assert stream.transfer_bytes == 12 * mib
        if batch == 1 and cached == 12:
            for path in tmp_path.glob("*.safetensors"):
                path.unlink()
        if batch == 5:
            bind_slots(model, stream, parked=True)
            bind_slots(model, stream, parked=False)


@torch.inference_mode()
def test_video_cache_retry_incomplete_block(tmp_path, monkeypatch):
    ref = _cache_checkpoint(tmp_path)
    monkeypatch.setenv("BR_VIDEO_CACHE_MIB", "12")
    model, _ = _load_cache_stack(tmp_path)
    x = torch.randn(3, 1024, device="cuda", dtype=torch.bfloat16)
    shard = tmp_path / "blocks.1.1.weight.safetensors"
    moved = shard.rename(tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        model(x)
    moved.rename(shard)
    assert torch.equal(model(x), ref(x))


def test_video_negative_cache_budget(tmp_path, monkeypatch):
    _cache_checkpoint(tmp_path)
    monkeypatch.setenv("BR_VIDEO_CACHE_MIB", "-1")
    with pytest.raises(ValueError):
        _load_cache_stack(tmp_path)
