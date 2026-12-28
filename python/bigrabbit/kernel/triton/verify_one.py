"""Gate one proposal and gather the corresponding packed target query in one launch."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["steps", "limit", "stride", "dummy"],
            do_not_specialize_on_alignment=["Scores", "Start", "Active", "Tokens", "Pages", "Ids", "Out"])
def _verify_one(Scores, Start, Active, Tokens, Pages, DummyToken, Header, Positions, Ids, Out, Requests,
                steps, limit, stride, dummy, threshold, BLOCK: tl.constexpr):
    j = tl.arange(0, BLOCK)
    score = tl.load(Scores + j * stride, j < steps, other=-float("inf"))
    kept = tl.min(tl.where(score >= threshold, steps, j), 0)
    start = tl.load(Start)
    count = tl.minimum(kept + 1, tl.maximum(limit - start - 1, 0))
    if Active is not None:
        count = tl.where(tl.load(Active) > 0, count, 0)
    # The two adjacent pairs supply device offsets and the host graph descriptor.
    tl.store(Header, 0)
    tl.store(Header + 1, count)
    tl.store(Header + 2, start)
    tl.store(Header + 3, count)
    live = j < count
    write = j <= steps
    position = start + j
    token = tl.load(Tokens + position, live, other=tl.where(j == 0, tl.load(DummyToken), 0))
    location = tl.load(Pages + position, live, other=dummy)
    tl.store(Positions + j, tl.where(live, position, 0), write)
    tl.store(Ids + j, token, write)
    tl.store(Out + j, location, write)
    tl.store(Requests + j, 0, write)


def prepare_one(verify, active, draft, engine, tokens, threshold, *, defer=False):
    req, steps = verify.reqs[0], draft.lengths[0]
    starts = verify.query_starts_device
    header = starts.new_empty(4)
    positions, ids, out = starts.new_empty((3, steps + 1))
    requests = starts.new_empty(steps + 1, dtype=torch.int64)
    _verify_one[(1,)](
        draft.confidence, starts, active, tokens[req.table_idx], engine.page_table[req.table_idx],
        tokens[engine.dummy_req.table_idx], header, positions, ids, out, requests,
        steps, req.max_device_len, draft.confidence.stride(-1), engine.dummy_location, threshold,
        max(32, triton.next_power_of_2(steps + 1)), num_warps=1)
    verify.query_indptr_device = header[:2]
    verify.query_lengths_device = header[1:2]
    verify.num_token_non_padded = header[1]
    pending = None
    shape = header[2:].view(2, 1)
    if defer:
        pending = shape.to("cpu", non_blocking=True), engine.stream.record_event()
        rows = steps + 1
    else:
        verify.query_rows = shape.tolist()
        rows = max(1, verify.query_rows[1][0])
    verify.positions, verify.input_ids, verify.out_loc = positions[:rows], ids[:rows], out[:rows]
    verify.query_requests_device = requests[:rows]
    return pending
