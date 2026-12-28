from unittest.mock import Mock, patch

import pytest
import torch

from bigrabbit.core import Req, SamplingParams
from bigrabbit.engine.admission import PendingReq
from bigrabbit.engine.cache import CacheManager
from bigrabbit.engine.table import TableManager
from bigrabbit.kvcache.linear_state_pool import LinearStatePool
from bigrabbit.models.config import LinearGatedDeltaGroupConfig
from bigrabbit.scheduler.llm.pause import PauseManager

from .cpu_scheduler import cpu_scheduler


@pytest.mark.parametrize(
    "policy, export_oom",
    [("baseline", False), ("continuation", False), ("baseline", True)],
)
def test_oom_recompute_preserves_complete_toolcall_anchor(policy, export_oom):
    group = LinearGatedDeltaGroupConfig(
        name="gdn",
        layer_ids=(0,),
        num_key_heads=1,
        num_value_heads=1,
        key_head_dim=4,
        value_head_dim=4,
        conv_kernel_dim=4,
        output_gate="silu",
    )
    pool = LinearStatePool(group, 8, torch.float32, torch.device("cpu"), tp_size=1)
    pages = torch.zeros((5, 128), dtype=torch.int32)
    cache = CacheManager(64, 1, pages, "radix", linear_state_pool=pool, policy=policy)
    table = TableManager(4, pages)
    sched = cpu_scheduler(cache, table)
    flow = sched.flow
    flow.worker = sched.worker
    sched.worker.drain = Mock()
    flow.engine.abort_forward = Mock()
    flow.engine.return_prefill = Mock()
    flow.requests = sched.prefill_manager.resources

    ids = torch.arange(1, 9, dtype=torch.int32)
    params = SamplingParams(max_tokens=24)
    anchor = 5
    free_slots = pool.num_free_slots
    rewritten = ids.clone()
    rewritten[anchor:] += 100

    def check_anchor():
        pending = PendingReq(uid=4, input_ids=rewritten, sampling_params=params)
        hit = cache.match_req(pending)
        if export_oom:
            assert hit.cached_len == 0
            assert hit.state is None
        else:
            assert hit.cached_len == anchor
            assert hit.state is not None
            for state in pool.state_views():
                assert torch.all(state[hit.state] == 7)
        assert table.available_size == 4
        cache.check_integrity()

    def start(uid, tokens):
        prompt = tokens[:3]
        pending = PendingReq(uid=uid, input_ids=prompt, sampling_params=params)
        handle = cache.match_req(pending)
        cache.lock(handle)
        req = Req(
            input_ids=tokens,
            table_idx=table.allocate(),
            cached_len=handle.cached_len,
            output_len=24,
            uid=uid,
            sampling_params=params,
            cache_handle=handle,
            prompt_len=len(prompt),
            arrival=1,
            linear_slot_idx=pool.alloc()[0],
        )
        if handle.cached_len:
            cache.write_row(req.table_idx, 0, handle.kv_indices)
            req.round_states = [handle.node]
        cache.allocate_paged([req])
        for state in pool.state_views():
            state[req.linear_slot_idx].fill_(7)
        return req

    def finish(req, length):
        req.cached_len = length
        cache.cache_req(req, finished=True)
        table.free(req.table_idx)

    if policy == "continuation":
        finish(start(1, ids[:2]), 2)
        finish(start(2, ids[:anchor]), anchor)
    req = start(3, ids)
    assert req.cached_len == (2 if policy == "continuation" else 0)
    req.cached_len = req.toolcall_anchor_len = anchor
    if export_oom:
        with patch.object(pool, "export", side_effect=torch.OutOfMemoryError):
            with pytest.raises(torch.OutOfMemoryError):
                cache.snapshot_toolcall_anchor([req])
    else:
        cache.snapshot_toolcall_anchor([req])
        req.cached_len = len(ids) - 1
        for state in pool.state_views():
            state[req.linear_slot_idx].fill_(9)
    with flow.discard({req: len(ids)}, [], recompute={req}):
        pass

    check_anchor()
    if export_oom:
        assert pool.num_free_slots == free_slots
        return
    if policy == "baseline":
        assert pool.num_free_slots == free_slots - 1

    prefill = sched.prefill_manager
    PauseManager(flow.requests, sched.decode_manager, prefill).recover_oom(req)
    resumed = prefill.schedule_next_batch(64).reqs[0]
    assert resumed.cached_len == anchor
    cache.allocate_paged([resumed])
    finish(resumed, len(ids))

    check_anchor()
