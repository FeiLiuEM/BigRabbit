import numpy as np
import pytest

from bigrabbit.kvcache.runtime_pool import Units


@pytest.mark.parametrize(
    "count, deficit, options, expected",
    [
        (2, 1, {}, []),
        (7, 1, {}, [3, 2]),
        (7, 2, {}, [3, 4, 2, 5]),
        (7, 4, {}, [3, 4, 2, 5, 6]),
        (7, 4, {"partial": False}, []),
    ],
)
def test_release_only_units_that_free_blocks(count, deficit, options, expected):
    class Blocks:
        granularity = 8
        units = []

    class Region:
        blocks = Blocks()
        # Six-byte units share adjacent blocks. Unit 1 is absent but needed
        # next, protecting blocks 0 and 1. Block 5 has an extra fixed reader.
        refs = np.array([1, 1, 2, 2, 2, 3], dtype=np.int64)

    region = Region()
    before = region.refs.copy()
    units = Units([(region, 0, 6, 6)])
    ordered = np.array([0, 7, 3, 4, 2, 5, 6], dtype=np.int64)[:count]
    result = units.release_candidates(ordered, np.array([1], dtype=np.int64), deficit, **options)
    assert result.dtype == np.int64
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(region.refs, before)
