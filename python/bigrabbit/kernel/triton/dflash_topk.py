"""Single-request top 16 over all FP32 DFlash2 scores."""

import torch
import triton
import triton.language as tl


@triton.jit
def _ordered(x):
    bits = x.to(tl.int32, bitcast=True)
    return bits ^ ((bits >> 31) & 0x7fffffff)


@triton.jit
def _peaks(X, Peaks, V: tl.constexpr):
    row = tl.program_id(1)
    tile = tl.program_id(0) * 8 + tl.arange(0, 8)
    ids = tile[:, None] * 128 + tl.arange(0, 128)[None, :]
    x = tl.load(X + row * V + ids, ids < V, -float("inf"))
    tl.store(Peaks + row * (V // 128) + tile, tl.max(_ordered(x), 1), tile < V // 128)


@triton.jit
def _winners(keys, width: tl.constexpr, tiles: tl.constexpr):
    # Follow Basalt's reverse-ID tie break. Keep each score and its position in one word.
    mask: tl.constexpr = width - 1
    index = mask - tl.arange(0, width)
    coarse = keys & -width
    winners = tl.topk(coarse | index, 16)
    # Only the bin containing the cutoff can change membership or ordering.
    cutoff = tl.min(winners, 0) & -width
    same = coarse == cutoff
    lo = tl.min(tl.where(same, keys, 2147483647), 0)
    hi = tl.max(tl.where(same, keys, -2147483648), 0)
    if lo != hi:
        fine = tl.where(coarse > cutoff, width + 1, tl.where(same, (keys & mask) + 1, 0))
        winners = tl.topk(fine * width | index, 16)
    ids = (~winners) & mask
    if not tiles:
        # CUDA emits strict winners, then ties, both in vocabulary order.
        scores = winners & -width
        ids = tl.where(scores == tl.min(scores, 0), width + ids, ids)
    return tl.sort(ids) & mask


@triton.jit
def _finish(X, Peaks, Unary, Ids, V: tl.constexpr, TILES: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.arange(0, TILES)
    peaks = tl.load(Peaks + row * (V // 128) + offsets, offsets < V // 128, -2147483648)
    # Every omitted tile has at least sixteen better words outside it.
    tiles = _winners(peaks, TILES, True)
    words = tl.reshape(tiles[:, None] * 128 + tl.arange(0, 128)[None, :], (2048,))
    picks = _winners(_ordered(tl.load(X + row * V + words)), 2048, False)
    ids = tl.gather(tiles, picks // 128, axis=0) * 128 + picks % 128
    dst = row * 16 + tl.arange(0, 16)
    tl.store(Unary + dst, tl.load(X + row * V + ids))
    tl.store(Ids + dst, ids)


def top16(logits):
    _, steps, vocab = logits.shape
    peaks = logits.new_empty((steps, vocab // 128), dtype=torch.int32)
    unary = logits.new_empty((1, steps, 16))
    ids = logits.new_empty(unary.shape, dtype=torch.int64)
    _peaks[(triton.cdiv(vocab, 1024), steps)](logits, peaks, vocab, num_warps=4)
    _finish[(steps,)](logits, peaks, unary, ids, vocab, triton.next_power_of_2(vocab // 128), num_warps=8)
    return unary, ids
