"""Causal attention over one short block of draft queries."""

import torch
import triton
import triton.language as tl


@triton.jit
def _window_part(Q, K, V, Indices, Qo, Kv, Part, Stats, stride_q, stride_k, stride_v,
                 LEFT: tl.constexpr, TILE: tl.constexpr, SPLITS: tl.constexpr):
    split, head, pair = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    n, m = tl.load(Qo + 1), tl.load(Kv + 1)
    if split * TILE >= m or pair * 2 >= n:
        return
    # As in Basalt's gqa_decode_mma, adjacent queries share one KV tile.
    i = tl.arange(0, 16)
    token = pair * 2 + i // 8
    h = head * 8 + i % 8
    col = tl.arange(0, 128)
    t = split * TILE + tl.arange(0, TILE)
    # The runtime pool interleaves every layer's K/V in a single token row.
    page = tl.load(Indices + t, t < m, other=0).to(tl.int64)
    loc = head * 128 + col[None, :]
    k = tl.load(K + page[:, None] * stride_k + loc, t[:, None] < m, other=0.)
    v = tl.load(V + page[:, None] * stride_v + loc, t[:, None] < m, other=0.)
    q = tl.load(Q + (token * stride_q + h * 128)[:, None] + col[None, :], token[:, None] < n, other=0.)
    scores = tl.dot(q, tl.trans(k)) * (1.4426950408889634 / tl.sqrt(128.))
    dist = (m - n + token)[:, None] - t[None, :]
    valid = (dist >= 0) & (dist <= LEFT)
    peaks = tl.max(tl.where(valid, scores, -1.e30), 1)
    p = tl.exp2(tl.where(valid, scores - peaks[:, None], -float('inf')))
    result = tl.dot(p.to(tl.bfloat16), v)
    offset = (token * 16 + h) * SPLITS + split
    tl.store(Part + offset[:, None] * 128 + col[None, :], result, token[:, None] < n)
    tl.store(Stats + offset * 2, peaks, token < n)
    tl.store(Stats + offset * 2 + 1, tl.sum(p, 1), token < n)


@triton.jit
def _window_sum(Part, Stats, Qo, Kv, Out, TILE: tl.constexpr, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if row >= tl.load(Qo + 1) * 16:
        return
    s = tl.arange(0, BLOCK)
    col = tl.arange(0, 128)
    valid = s * TILE < tl.load(Kv + 1)
    offset = row * SPLITS + s
    peaks = tl.load(Stats + offset * 2, valid, other=-1.e30)
    sums = tl.load(Stats + offset * 2 + 1, valid, other=0.)
    values = tl.load(Part + offset[:, None] * 128 + col[None, :], valid[:, None], other=0.)
    scale = tl.exp2(peaks - tl.max(peaks, 0))
    out = tl.sum(values * scale[:, None], 0) / tl.sum(sums * scale, 0)
    tl.store(Out + row * 128 + col, out)


def window_attention(q, k, v, indices, qo_indptr, kv_indptr, window_left, scratch):
    """Read staged token indices. Only the live query prefix participates."""
    rows = len(q)
    tile = 64
    splits = triton.cdiv(window_left + rows, tile)
    part = scratch.view(torch.float32)
    stats = part[rows * 16 * splits * 128:]
    out = q.new_empty(q.shape)
    _window_part[(splits, 2, triton.cdiv(rows, 2))](
        q, k, v, indices, qo_indptr, kv_indptr, part, stats, q.stride(0), k.stride(0), v.stride(0),
        window_left, tile, splits, num_warps=2)
    _window_sum[(rows * 16,)](
        part, stats, qo_indptr, kv_indptr, out, tile, splits, triton.next_power_of_2(splits),
        num_warps=4)
    return out
