from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from bigrabbit.kvcache.prefix_policy import INPUT, BaselinePolicy
from bigrabbit.kvcache.radix_cache import RadixCache

PAGE = 64


class HostCopy:
    units = 1

    def __init__(self, allocated_bytes=64):
        self.refs = 1
        self.allocated_bytes = allocated_bytes

    def spans(self, start, count):
        return [SimpleNamespace(copy=self)]

    def release(self):
        self.refs -= 1


@pytest.fixture
def cache():
    return RadixCache(
        torch.device("cpu"), page_size=PAGE, policy=BaselinePolicy(),
        stats=Counter(), has_state=True,
    )


def backup(cache, session, turn=1):
    length = PAGE * turn
    query = torch.arange(length + 1, dtype=torch.int32) + session * 1024
    _, _, _, node = cache.insert(
        query[:-1], query[:-1].clone(), state=session * 10 + turn,
        purpose=INPUT, update_after=length - PAGE,
    )
    plan = cache.plan_backup(node)
    state = HostCopy(allocated_bytes=16)
    cache.finish_backup(plan, [[HostCopy()] for _ in plan.kv], [], [state])
    return query, node, state


def check_restore(cache, query, node):
    hit = cache.match(query)
    assert hit.restore is node
    assert hit.restore_len == (len(query) - 1 if node is not None else 0)


@pytest.mark.parametrize("prioritize", [False, True])
def test_superseded_state_precedes_older_session_only_when_enabled(cache, prioritize):
    single_ids, single, single_state = backup(cache, 1)
    early_ids, early, early_state = backup(cache, 2)
    latest_ids, latest, _ = backup(cache, 2, 2)
    cache.offload_idle()

    def released():
        return single_state.refs == 0 or early_state.refs == 0

    if prioritize:
        cache.evict_host(released, restore_targets=set())
    else:
        cache.evict_host(released)
    check_restore(cache, single_ids, single if prioritize else None)
    check_restore(cache, early_ids, None if prioritize else early)
    check_restore(cache, latest_ids, latest)


def test_waiting_session_is_last_but_reclaimable(cache):
    waiting_ids, waiting, waiting_state = backup(cache, 1)
    other_ids, _, other_state = backup(cache, 2)
    cache.offload_idle()
    cache.wait(waiting, 1)
    cache.evict_host(lambda: other_state.refs == 0, restore_targets={waiting})
    check_restore(cache, waiting_ids, waiting)
    check_restore(cache, other_ids, None)

    cache.evict_host(lambda: waiting_state.refs == 0, restore_targets={waiting})
    cache.wait(waiting, -1)
    assert waiting_state.refs == 0
    check_restore(cache, waiting_ids, None)


def test_reach_three_preserves_latest_history_but_releases_ancestor_state(cache):
    early_ids, _, early_state = backup(cache, 1)
    latest_ids, latest, _ = backup(cache, 1, 2)
    other_ids, other, _ = backup(cache, 2)
    cache.offload_idle()
    cache.wait(latest, 1)
    cache.evict_host(lambda: False, reach=3, restore_targets={latest})
    cache.wait(latest, -1)

    assert early_state.refs == 0
    check_restore(cache, early_ids, None)
    check_restore(cache, latest_ids, latest)
    check_restore(cache, other_ids, other)


def test_reach_three_releases_waiting_old_state_last(cache):
    waiting_ids, waiting, waiting_state = backup(cache, 1)
    first_ids, first, _ = backup(cache, 1, 2)
    other_ids, _, other_state = backup(cache, 2)
    second_ids, second, _ = backup(cache, 2, 2)
    cache.offload_idle()
    cache.wait(waiting, 1)
    cache.evict_host(lambda: other_state.refs == 0, reach=3, restore_targets={waiting})
    check_restore(cache, other_ids, None)
    check_restore(cache, waiting_ids, waiting)

    cache.evict_host(lambda: False, reach=3, restore_targets={waiting})
    cache.wait(waiting, -1)
    assert waiting_state.refs == 0
    check_restore(cache, waiting_ids, None)
    check_restore(cache, first_ids, first)
    check_restore(cache, second_ids, second)


def test_active_kv_path_only_releases_unused_host_state(cache):
    _, early, state = backup(cache, 1)
    cache.offload_idle(keep_kv=True)
    ids, latest, latest_state = backup(cache, 1, 2)
    handle = cache.match(ids)
    assert handle.cached_len == 2 * PAGE
    cache.lock(handle)

    def check_protected(**options):
        assert cache.host_freeable_bytes(**options) == 0
        cache.evict_host(lambda: False, **options)
        assert state.refs == latest_state.refs == 1

    check_protected()
    cache.wait(early, 1)
    check_protected(restore_targets={early})
    cache.wait(early, -1)
    cache.hold(early, 1)
    check_protected(restore_targets=set())
    cache.hold(early, -1)

    assert cache.host_freeable_bytes(restore_targets=set()) == state.allocated_bytes
    cache.evict_host(lambda: False, restore_targets=set())
    assert state.refs == 0
    assert latest_state.refs == 1
    assert cache.host_freeable_bytes(restore_targets=set()) == 0
    assert torch.equal(handle.get_matched_indices(), ids[:-1])
    cache.unlock(handle)
    assert cache.match(ids).cached_len == 2 * PAGE
    cache.offload_idle()
    check_restore(cache, ids, latest)
