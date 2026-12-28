import pytest
import torch

from bigrabbit.core import Batch, Req, SamplingParams
from bigrabbit.engine.admission import ChunkedReq, PendingReq
from bigrabbit.engine.cache import CacheManager
from bigrabbit.engine.forcing import take_forced
from bigrabbit.engine.forward import ForwardOOM
from bigrabbit.engine.requests import RequestResources
from bigrabbit.engine.table import TableManager
from bigrabbit.kvcache.radix_cache import CacheHandle
from bigrabbit.scheduler.llm.decode import DecodeManager
from bigrabbit.scheduler.llm.pause import PauseManager
from bigrabbit.scheduler.llm.prefill import PrefillManager


def request_row(i, *, prompt=False, cls=Req):
    row = cls(
        uid=100 + i, arrival=10 - i, table_idx=i,
        input_ids=torch.tensor([1, 2, 3, 10 + i], dtype=torch.int32),
        prompt_len=4 if prompt else 2, cached_len=1 if prompt else 3,
        output_len=9 if prompt else 7, sampling_params=SamplingParams(max_tokens=9),
        cache_handle=CacheHandle(0, None, torch.empty(0, dtype=torch.int32)),
    )
    if not prompt:
        row.forced_ids = (3, 10 + i, 50 + i)
        row.forced_taken = 2
    return row


@pytest.mark.parametrize("mode", ["decode", "prefill", "chunk"])
@pytest.mark.parametrize("allocated", [False, True])
def test_no_riders(mode, allocated):
    cls = ChunkedReq if mode == "chunk" else Req
    row = request_row(0, prompt=mode != "decode", cls=cls)
    batch = Batch(reqs=[row], decode_size=int(mode == "decode"))
    batch.pages_allocated = allocated
    failure = ForwardOOM(batch, None)
    assert dict(failure.rows) == {row: 4 if allocated else row.cached_len}
    assert not failure.riders


@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize("cancel", [False, True])
def test_failed_prefill(separate, cancel):
    rows = [request_row(i) for i in range(3)]
    prompt = request_row(3, prompt=True)
    if separate:
        batch = Batch(reqs=[prompt], decode_size=0)
        riders = Batch(reqs=rows, decode_size=3)
        riders.pages_allocated = True
    else:
        batch = Batch(reqs=[*rows, prompt], decode_size=3)
        riders = None
    batch.pages_allocated = True
    assert take_forced(riders or batch)[:3] == [50, 51, 52]
    rows[1].aborted = cancel
    failure = ForwardOOM(batch, riders)
    assert dict(failure.rows) == {row: 4 for row in [*rows, prompt]}
    active = [row for row in rows if not row.aborted]
    assert set(failure.riders) == set(active)
    retry = Batch(reqs=active, decode_size=len(active))
    assert take_forced(retry) == ([50, 52] if cancel else [50, 51, 52])


@pytest.fixture
def replays():
    pages = torch.empty((9, 128), dtype=torch.int32)
    cache = CacheManager(256, 1, pages, "naive")
    resources = RequestResources(cache, TableManager(8, pages))
    decode = DecodeManager(page_size=1)
    prefill = PrefillManager(resources, decode)
    pause = PauseManager(resources, decode, prefill)
    rows = [request_row(i) for i in range(3)]
    for i, row in enumerate(rows):
        row.toolcall_anchor_len = 3
        row.thinking_left = 5 + i
        pause.recover_oom(row)
    return prefill, rows


def test_replay_one_at_a_time(replays):
    prefill, rows = replays
    assert [p.uid for p in prefill.pending_list] == [102, 101, 100]
    tokens = torch.tensor([1, 2, 8], dtype=torch.int32)
    prefill.requeue(PendingReq(103, tokens, SamplingParams(max_tokens=9), arrival=11))
    for i in (2, 1, 0):
        pending = prefill.pending_list[0]
        assert pending.paused is rows[i] and pending.oom_replay
        assert pending.arrival == 10 - i
        assert pending.input_ids.tolist() == [1, 2, 3, 10 + i]
        assert (pending.prompt_len, pending.output_len) == (2, 7)
        batch = prefill.schedule_next_batch(64)
        assert batch.decode_size == 0
        assert [row.uid for row in batch.reqs] == [100 + i]
        row = batch.reqs[0]
        assert row.input_ids.tolist() == [1, 2, 3, 10 + i]
        assert row.prompt_len == 2
        assert (row.toolcall_anchor_len, row.thinking_left) == (3, 5 + i)
        assert (row.forced_ids, row.forced_taken) == ((3, 10 + i, 50 + i), 2)
    assert [r.uid for r in prefill.schedule_next_batch(64).reqs] == [103]
    assert not prefill.pending_list


def test_abort_before_replay(replays):
    prefill, _ = replays
    prefill.abort_req(102)
    assert [p.uid for p in prefill.pending_list] == [101, 100]
    assert [r.uid for r in prefill.schedule_next_batch(64).reqs] == [101]
