from types import SimpleNamespace

import pytest

from bigrabbit.engine.forward import prefill_tiles


@pytest.mark.parametrize("spans", [[(0, 256)], [(64, 143), (0, 42)]])
def test_text_tiles_smaller_than_save_interval(spans):
    requests = [SimpleNamespace(cached_len=a, device_len=b) for a, b in spans]
    cursor = {i: req.cached_len for i, req in enumerate(requests)}

    for tile in prefill_tiles(requests, 32, 64):
        assert 0 < sum(end - start for _, start, end in tile) <= 32
        for i, start, end in tile:
            assert start == cursor[i] < end <= requests[i].device_len
            cursor[i] = end

    assert cursor == {i: req.device_len for i, req in enumerate(requests)}
