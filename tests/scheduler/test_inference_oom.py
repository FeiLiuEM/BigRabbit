from collections import deque
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from .cpu_scheduler import cpu_scheduler

from bigrabbit.core import Batch, Req, SamplingParams
from bigrabbit.engine import ForwardOutput
from bigrabbit.engine.admission import ChunkedReq, PendingReq
from bigrabbit.engine.cache import CacheManager
from bigrabbit.engine.forward import ForwardInput
from bigrabbit.engine.table import TableManager
from bigrabbit.kvcache.radix_cache import CacheHandle
from bigrabbit.message import DetokenizeMsg, ErrorReplyMsg
from bigrabbit.scheduler.llm.batch_composition import LegacyBatchComposer
from bigrabbit.scheduler.llm.pause import PauseManager


@pytest.fixture
def runtime():
    pages = torch.zeros((9, 128), dtype=torch.int32)
    cache = CacheManager(256, 1, pages, "naive")
    table = TableManager(8, pages)
    sched = cpu_scheduler(cache, table)
    replies = []
    sched.control = None
    sched._closed_wave = None
    sched._running_uids = set()
    sched._engine_sent_at = float("inf")
    sched._prefix_status_at = float("inf")
    sched.flow._prefill_events = deque()
    sched._pending_rebuild = None
    sched._inflight = []
    sched.prefill_budget = 64
    sched.receive_msg = lambda blocking: []
    sched.send_result = replies.extend
    sched.worker.drain = Mock()
    sched.worker.wait_for_execution = Mock()
    sched.worker.execution_stream = nullcontext
    sched.flow.worker = sched.worker
    sched.flow.engine.can_recover_oom = lambda exc: isinstance(exc, torch.OutOfMemoryError)
    sched.flow.engine.abort_forward = Mock()
    sched.flow.engine.return_prefill = Mock()
    sched.flow.engine.prefill_scope = nullcontext
    sched.flow.requests = sched.prefill_manager.resources
    sched.pause_manager = PauseManager(
        sched.flow.requests, sched.decode_manager, sched.prefill_manager
    )
    return sched, table, cache, replies


def request(table, uid, *, decode=False):
    return Req(
        input_ids=torch.tensor([uid, 20, 30, 40], dtype=torch.int32),
        table_idx=table.allocate(),
        cached_len=0,
        output_len=7 if decode else 8,
        uid=uid,
        sampling_params=SamplingParams(max_tokens=8),
        cache_handle=CacheHandle(0, None, torch.empty(0, dtype=torch.int32)),
        prompt_len=3 if decode else 4,
        arrival=uid,
    )


def enqueue_prompt(sched):
    sched.prefill_manager.requeue(
        PendingReq(
            uid=4,
            input_ids=torch.tensor([4, 20, 30, 40, 50, 60], dtype=torch.int32),
            sampling_params=SamplingParams(max_tokens=8),
            arrival=4,
        )
    )


def device_result(batch, token):
    (req,) = batch.reqs
    req.complete_one()
    tokens = torch.tensor([token], dtype=torch.int32)
    return ForwardInput(batch, None, None, None), ForwardOutput(tokens, tokens, Mock())


def check_error(replies):
    (error,) = [msg for msg in replies if isinstance(msg, ErrorReplyMsg)]
    assert (error.uid, error.code) == (4, "inference_memory_exhausted")
    assert not any(msg.finished for msg in replies if isinstance(msg, DetokenizeMsg))


def fail_wave(runtime, prefill, riders):
    sched, table, cache, replies = runtime
    cache.allocate_paged([*riders, prefill])
    for req in riders:
        req.cached_len = 3
    sched.decode_manager.filter_reqs(riders)

    def advance_wave():
        wave.active = False
        raise torch.OutOfMemoryError("wave")

    wave = SimpleNamespace(
        active=True,
        prefill_batch=Batch(reqs=[prefill], decode_size=0),
        rider_batch=Batch(reqs=riders, decode_size=len(riders)) if riders else None,
        wave_reqs=[prefill],
        snapshot=dict,
        release_inputs=Mock(),
        advance_wave=advance_wave,
    )
    wave.prefill_batch.pages_allocated = True
    if riders:
        wave.rider_batch.pages_allocated = True
    sched.flow.wave = wave
    sched.wave_loop()

    check_error(replies)
    assert table.available_size == 8
    cache.check_integrity()


def test_wave_oom_requeues_riders(runtime):
    sched, table, cache, replies = runtime
    riders = [request(table, uid, decode=True) for uid in (1, 2, 3)]
    expected = [(req.uid, req.input_ids.tolist()) for req in riders]

    fail_wave(runtime, request(table, 4), riders)

    pending = sched.prefill_manager.pending_list
    assert sorted((p.uid, p.input_ids.tolist()) for p in pending) == expected
    for _ in riders:
        replay = sched.prefill_manager.schedule_next_batch(64)
        cache.allocate_paged(replay.reqs)
        replay.pages_allocated = True
        sched._process_last_data(device_result(replay, 60))
    sent = [msg for msg in replies if isinstance(msg, DetokenizeMsg)]
    assert sorted((m.uid, m.next_token, m.finished) for m in sent) == [
        (1, 60, False),
        (2, 60, False),
        (3, 60, False),
    ]


def test_wave_oom_clears_chunk(runtime):
    sched, *_ = runtime
    enqueue_prompt(sched)
    (chunk,) = sched.prefill_manager.schedule_next_batch(4).reqs
    assert isinstance(chunk, ChunkedReq)

    fail_wave(runtime, chunk, [])

    assert not sched.prefill_manager.pending_list


def test_overlap_oom_preserves_inflight_token_once(runtime):
    sched, table, cache, replies = runtime
    rider = request(table, 1, decode=True)
    cache.allocate_paged([rider])
    rider.cached_len = 3
    previous = Batch(reqs=[rider], decode_size=1)
    previous.pages_allocated = True
    sched._inflight.append(device_result(previous, 50))
    sched.decode_manager.filter_reqs([rider])
    enqueue_prompt(sched)
    sched.batch_composer = LegacyBatchComposer(sched.prefill_manager, sched.decode_manager)
    sched.flow.batches.prepare = Mock(side_effect=torch.OutOfMemoryError("overlap"))

    sched.overlap_loop()

    check_error(replies)
    (sent,) = [msg for msg in replies if isinstance(msg, DetokenizeMsg)]
    assert (sent.uid, sent.next_token) == (1, 50)
    assert table.available_size == 7
    assert not sched.prefill_manager.pending_list
    (active,) = sched.decode_manager.schedule_next_batch().reqs
    assert (active.uid, active.input_ids.tolist()) == (1, [1, 20, 30, 40, 50])
