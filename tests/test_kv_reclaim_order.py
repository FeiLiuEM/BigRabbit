import numpy as np
import pytest

from bigrabbit.kvcache.residency import reclaim_order


@pytest.mark.parametrize(
    "protected, expected",
    [
        (False, [0, 13, 1, 8, 4, 10, 6]),
        (True, [0, 13, 1, 8, 4, 10, 6, 2, 11, 3, 7, 12, 5]),
    ],
)
def test_reclaim_order_counts_only_resident_history(protected, expected):
    resident = np.ones(14, dtype=np.bool_)
    resident[9] = False
    pages = np.flatnonzero(resident)[::-1]
    histories = [
        np.array([5, 6, 1, 8, 10, 2, 9, 7], dtype=np.int64),
        np.array([5, 6, 4, 11, 12], dtype=np.int64),
        np.array([5, 3], dtype=np.int64),
    ]
    # Page 9 consumes no allowance, so 2 and 7 are both protected.
    result = reclaim_order(pages, histories, resident, 2, protected=protected)
    np.testing.assert_array_equal(result, expected)


def test_shared_pages_follow_the_reader_with_the_fewest_remaining_pages():
    pages = np.array([1, 2], dtype=np.int64)
    histories = [np.array(h, dtype=np.int64) for h in ([1, 3, 4, 5, 6], [1], [2, 7], [2, 8])]
    result = reclaim_order(pages, histories, np.ones(9, dtype=np.bool_), 2, protected=True)
    np.testing.assert_array_equal(result, [2, 1])


@pytest.mark.parametrize("protected, expected", [(False, [1]), (True, [1, 6, 2])])
def test_shared_prefix_is_excess_only_for_all_readers(protected, expected):
    pages = np.array([6, 2, 1], dtype=np.int64)
    # Both readers have moved past 1, but the second still needs 2 in its allowance.
    histories = [np.array(h, dtype=np.int64) for h in ([1, 2, 3, 4], [1, 2, 5], [6])]
    result = reclaim_order(pages, histories, np.ones(7, dtype=np.bool_), 2, protected=protected)
    np.testing.assert_array_equal(result, expected)
