from types import SimpleNamespace

import numpy as np
import pytest

from bigrabbit.kvcache.runtime_pool import Units


class Region:
    def __init__(self):
        self.blocks = SimpleNamespace(granularity=2 * 1024**2, units=[])
        # Pages 0–4 are resident. Page 2 shares a block with 1 and another with 3.
        self.refs = np.array([2, 2, 2, 1, 0], dtype=np.int64)


@pytest.mark.parametrize("deficit", [1, 2])
def test_reclaim_shared_blocks_without_evicting_extra_pages(deficit):
    page_bytes = 1536 * 1024
    units = Units([(Region(), 0, page_bytes, page_bytes)])
    evicted = units.release_candidates(
        np.array([1, 3, 2], dtype=np.int64), np.array([5], dtype=np.int64), deficit, partial=True
    )

    assert len(evicted) == deficit + 1
    assert 2 in evicted
    assert len(set(evicted) & {1, 3}) == deficit
