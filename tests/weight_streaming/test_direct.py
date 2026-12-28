"""Exercise checkpoint byte ranges on CPU with page-aligned staging."""
import errno
import mmap
import os

import pytest
import torch
from safetensors.torch import save_file

from bigrabbit.runtime.shards import ShardReader
from bigrabbit.runtime import direct

pytestmark = pytest.mark.skipif(not hasattr(os, "O_DIRECT"), reason="requires Linux direct I/O")


def allocate(size):
    return torch.frombuffer(mmap.mmap(-1, size), dtype=torch.uint8)


def test_indexed_shard_map_is_read_only(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text(
        '{"weight_map": {"q": "a.safetensors", "k": "b.safetensors", "v": "a.safetensors"}}'
    )
    reader = ShardReader(str(tmp_path), torch.device("cpu"))
    a, b = str(tmp_path / "a.safetensors"), str(tmp_path / "b.safetensors")
    assert reader.file_map == {"q": a, "k": b, "v": a}
    with pytest.raises(TypeError):
        reader.file_map["q"] = b


@pytest.mark.parametrize("budget", [0, 8192, 32768, 131072])
def test_direct(tmp_path, monkeypatch, budget):
    monkeypatch.setattr(direct, "alloc_registered_bytes", allocate)
    monkeypatch.setattr(direct, "_CHUNK", 4096)
    names = [[f"{i}.bias", f"{i}.weight"] for i in range(3)]
    data = {}
    host = {}
    for bias, weight in names:
        buf = allocate(16384).view(torch.bfloat16)
        host[bias], host[weight] = buf[:13], buf[128:6315]
        data[bias], data[weight] = torch.randn_like(host[bias]), torch.randn_like(host[weight])
    path = tmp_path / "model.safetensors"
    save_file(data, path)
    reader = ShardReader(str(tmp_path), torch.device("cpu"))
    targets = [{name: host[name] for name in layer} for layer in names]
    source = direct.DirectSource(reader.file_map, targets, {k: (k,) for k in data}, budget)
    assert source.cached_bytes <= budget
    ring = allocate(32768)
    for step in range(2):
        if step and not source.bytes:
            path.unlink()
        for i, keys in enumerate(names):
            ring.zero_()
            source.load(i, ring)
            slot = allocate(16384)
            source.copy(i, ring, slot)
            for key in keys:
                t = host[key]
                out = slot.view(t.dtype).as_strided(t.shape, t.stride(), t.storage_offset())
                assert torch.equal(out, data[key])
        source.close()
        assert not source.fds and source.pool is None


def test_unsupported_and_short_read(tmp_path, monkeypatch):
    path = tmp_path / "model.safetensors"
    t = torch.arange(3000).bfloat16()
    save_file({"w": t}, path)
    reader = ShardReader(str(tmp_path), torch.device("cpu"))
    source = direct.DirectSource(reader.file_map, [{"w": t}], {"w": ("w",)}, 0)
    original = os.open

    def reject_direct(path, flags):
        if flags & os.O_DIRECT:
            raise OSError(errno.EINVAL, "unsupported")
        return original(path, flags)

    monkeypatch.setattr(direct.os, "open", reject_direct)
    ring = allocate(16384)
    source.load(0, ring)
    assert not source.direct
    slot = allocate(6000)
    source.copy(0, ring, slot)
    assert torch.equal(slot.view(t.dtype), t)
    source.close()
    path.write_bytes(b"")
    with pytest.raises(OSError, match="short checkpoint read"):
        source.load(0, ring)
    assert not source.fds and source.pool is None


def test_fused_ranges_across_shards(tmp_path):
    from bigrabbit.models.qwen3_5_moe.weight import stream_parts

    name = "model.layers.0.self_attn.qkv_proj.weight"
    keys = [f"model.language_model.layers.0.self_attn.{p}_proj.weight" for p in "qkv"]
    q, k, v = [torch.randn(rows, 128, dtype=torch.bfloat16) for rows in (16, 8, 8)]
    save_file({keys[2]: v, keys[0]: q}, tmp_path / "a.safetensors")
    save_file({keys[1]: k}, tmp_path / "b.safetensors")
    reader = ShardReader(str(tmp_path), torch.device("cpu"))
    parts = stream_parts([name], reader.names())
    assert parts[name] == tuple(keys)
    with pytest.raises(ValueError, match="missing checkpoint"):
        stream_parts([name], keys[:2])
    target = allocate(16384).view(q.dtype).view(-1, 128)[1:33]
    source = direct.DirectSource(reader.file_map, [{name: target}], parts, 0)
    ring, slot = allocate(32768), allocate(16384)
    try:
        source.load(0, ring)
        source.copy(0, ring, slot)
        assert torch.equal(slot.view(q.dtype).view(-1, 128)[1:33], torch.cat([q, k, v]))
    finally:
        source.close()
    with pytest.raises(ValueError, match="shape mismatch"):
        direct.DirectSource(reader.file_map, [{name: target[:-1]}], parts, 0)
