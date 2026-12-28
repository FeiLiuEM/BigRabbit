"""Short per-layer embedding windows."""

import torch
import triton
import triton.language as tl


@triton.jit
def _request(Cu, row, REQUESTS: tl.constexpr, BLOCK: tl.constexpr):
    # Exclude the final offset so graph padding belongs to the last request.
    i = tl.arange(0, BLOCK)
    starts = tl.load(Cu + i, i < REQUESTS, other=0)
    req = tl.sum(((i < REQUESTS) & (starts <= row)).to(tl.int32), 0) - 1
    return req, tl.load(Cu + req)


@triton.jit
def _previous(Ids, Context, req, first, row):
    return tl.load(Ids + row - 1, row > first, other=tl.load(Context + 2 * req + 1)).to(tl.int64)


@triton.jit
def _row_ids(Ids, Cu, Context, Multipliers, Sizes, Offsets, Out, eos,
             REQUESTS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    req, first = _request(Cu, row, REQUESTS, BLOCK)
    current = tl.load(Ids + row).to(tl.int64)
    prev = _previous(Ids, Context, req, first, row)
    old = tl.load(Context + 2 * req + (row > first).to(tl.int32))
    older = tl.load(Ids + row - 2, row > first + 1, other=old).to(tl.int64)
    older = tl.where(prev == eos, eos, older)
    pair = (current * tl.load(Multipliers)) ^ (prev * tl.load(Multipliers + 1))
    triple = pair ^ (older * tl.load(Multipliers + 2))
    h = tl.arange(0, 16)
    size = tl.load(Sizes + h)
    rem = tl.where(h < 8, pair, triple) % size
    tl.store(Out + 16 * row + h, rem + tl.where(rem < 0, size, 0) + tl.load(Offsets + h))


def row_ids(meta, embedding):
    rows, requests = meta.input_ids.numel(), len(meta.seq_lens)
    out = meta.input_ids.new_empty((rows, 16), dtype=torch.int64)
    _row_ids[(rows,)](
        meta.input_ids, meta.cu_seqlens, meta.ngram_context, embedding.layer_multipliers,
        embedding.ngram_heads_vocab_sizes, embedding.ngram_heads_offsets, out, embedding.eos_token_id,
        requests, triton.next_power_of_2(requests), num_warps=1)
    return out


@triton.jit
def _verify_window(X, Weight, State, Slots, Cu, Ids, Context, Records, Inputs, History, Tokens, Out,
                   stride_x, stride_state, stride_hr, stride_hi, stride_tr, stride_ti,
                   WIDTH: tl.constexpr, REQUESTS: tl.constexpr, B: tl.constexpr, BLOCK: tl.constexpr):
    row, part = tl.program_id(0), tl.program_id(1)
    req, first = _request(Cu, row, REQUESTS, B)
    slot = tl.load(Slots + req)
    record = tl.load(Records + row)
    col = tl.load(Inputs + row) if Inputs is not None else 0
    if part == 0:
        dst = Tokens + record * stride_tr + col * stride_ti
        tl.store(dst, _previous(Ids, Context, req, first, row))
        tl.store(dst + 1, tl.load(Ids + row))

    # As in Basalt's ple_win_conv_dev, the same window feeds the taps and snapshot.
    d = part * BLOCK + tl.arange(0, BLOCK)
    src = State + slot * stride_state + d * 9
    dst = History + record * stride_hr + col * stride_hi + d * 9
    acc = tl.full((BLOCK,), 0., tl.float32)
    for i in tl.static_range(10):
        pos = row + i - 9
        old = tl.load(src + row - first + i, (d < WIDTH) & (pos < first), other=0.)
        value = tl.load(X + pos * stride_x + d, (d < WIDTH) & (pos >= first), other=old)
        if i > 0:
            tl.store(dst + i - 1, value, d < WIDTH)
        if i % 3 == 0:
            weight = tl.load(Weight + 4 * d + i // 3, d < WIDTH, other=0.)
            acc += value.to(tl.float32) * weight.to(tl.float32)
    tl.store(Out + row * WIDTH + d, acc, d < WIDTH)


def verify_window(x, weight, states, meta, history, tokens):
    rows, width = x.shape
    requests = len(meta.seq_lens)
    records = meta.verify
    out = x.new_empty(x.shape)
    _verify_window[(rows, triton.cdiv(width, 128))](
        x, weight, states, meta.state_slots, meta.cu_seqlens, meta.input_ids, meta.ngram_context,
        records[0], records[1] if len(records) == 2 else None, history, tokens, out,
        x.stride(0), states.stride(0), history.stride(0), history.stride(1), tokens.stride(0),
        tokens.stride(1), width, requests, triton.next_power_of_2(requests), 128,
        num_warps=4, enable_fp_fusion=False)
    return out
