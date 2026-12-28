import pytest
import torch
from safetensors.torch import save_file

from bigrabbit.runtime.dense import build_dense_stream
from bigrabbit.runtime.shards import ShardReader


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Disk streaming requires CUDA")
def test_disk_stream_park_and_resume(tmp_path):
    device = torch.device("cuda", 0)
    base = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    weights = {f"layers.{i}.weight": base + i for i in range(3)}
    save_file(weights, str(tmp_path / "model.safetensors"))
    layouts = [{name: weight.to("meta")} for name, weight in weights.items()]
    stream = build_dense_stream(
        layouts,
        lambda layouts, names: {name: (name,) for name in names},
        backend="disk",
        device=device,
        open_reader=lambda: ShardReader(str(tmp_path), torch.device("cpu")),
        budget=0,
    )

    def check_layers():
        for index, (name, expected) in enumerate(weights.items()):
            actual = stream.run(index, lambda name=name: stream.device_views[name].clone())
            assert actual.device == device
            torch.testing.assert_close(actual.cpu(), expected)

    try:
        check_layers()
        for parked in (True, True, False):
            views = stream.slot_views(parked=parked)
            for name in weights:
                assert views[name].device == (torch.device("cpu") if parked else device)
        check_layers()
    finally:
        stream.reset()
