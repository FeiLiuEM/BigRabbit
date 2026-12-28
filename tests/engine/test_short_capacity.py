from types import SimpleNamespace

import pytest

from bigrabbit.engine.capacity import RuntimeCapacity


@pytest.mark.parametrize("length,bound", [
    (786432, 64), (786367, 64), (786368, 64), (786369, 64), (786432, 3),
])
def test_short_rows(length, bound):
    config = SimpleNamespace(
        page_size=64, max_seq_len=length, running_bound=bound, cache_type="naive",
        model_config=SimpleNamespace(has_linear_attention=False, linear_attention_group=lambda: None),
        enable_gdn_replayssm=False,
    )
    pool = SimpleNamespace(
        runtime_banks=lambda config: [(1, 4096)],
        runtime_window_banks=lambda config: [(1, 65536)],
        runtime_request_window=lambda config: 16,
        runtime_write_banks=lambda config: [],
        runtime_scratch_banks=lambda config: [],
    )
    plan = RuntimeCapacity(config, pool, None, 2097152, None, lambda n: 0, lambda n: 0)
    budget = plan.minimum(1)
    expected = max(n for n in range(1, bound + 1) if plan.requests(n) <= budget)
    assert plan.short_rows() == expected
    if (length, bound) == (786432, 64):
        assert expected > 1 and plan.minimum(expected) > budget
    if bound == 3:
        assert expected == bound
