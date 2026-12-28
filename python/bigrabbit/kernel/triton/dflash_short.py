"""Greedy DFlash2 proposals over contiguous FP8 head rows and request-local words."""

import torch
import triton
import triton.language as tl

BASE_SIZE = 32768


def supports(head, model, dtype):
    from bigrabbit.kernel.triton.e4m3_compat import e4m3_native
    from bigrabbit.kernel.triton.fp8_pertensor_linear import Fp8LMHead

    return (isinstance(head, Fp8LMHead) and dtype == torch.bfloat16
            and head.weight.is_cuda and e4m3_native() and head.weight.dtype == torch.float8_e4m3fn
            and head.weight.shape == (248320, 2048) and head.weight.is_contiguous()
            and head.num_embeddings == head.weight.shape[0]
            and head.weight_scale.shape == (248320,) and head.weight_scale.is_contiguous()
            and head.input_scale is None and head.bias is None
            and model.output_multiplier == 1.0 and not model.final_logit_softcapping
            and model.candidate_selector.top_k == 16
            and model.candidate_selector.predecessor_codebook.embedding_dim == 256)


@triton.jit
def _recent(Pool, Tables, Firsts, Recent, stride, N: tl.constexpr):
    req = tl.program_id(0)
    slot = tl.load(Tables + req).to(tl.int64)
    j = tl.arange(0, 512)
    pos = tl.load(Firsts + req) - 511 + j
    ids = tl.load(Pool + slot * stride + pos, pos >= 0, -1)
    ordered = tl.sort(tl.where((ids >= N) & (ids < 248320), ids, 248320))
    prev = tl.gather(ordered, tl.maximum(j - 1, 0), axis=0)
    keep = (ordered < 248320) & ((j == 0) | (ordered != prev))
    tl.store(Recent + req * 512 + j, tl.where(keep, ordered, -1))


def recent_ids(pool, tables, firsts, recent=None):
    if recent is None:
        recent = tables.new_empty((len(tables), 512))
    _recent[(len(tables),)](pool, tables, firsts, recent, pool.stride(0), BASE_SIZE, num_warps=4)
    return recent


@triton.jit(do_not_specialize=["rows"], do_not_specialize_on_alignment=["Cu"])
def _project(H, W, S, Recent, X, Peaks, Cu, rows, TILES: tl.constexpr, BM: tl.constexpr):
    group, tile = tl.program_id(0), tl.program_id(1)
    col = tile * 128 + tl.arange(0, 128)
    if Cu is None:
        row = group * BM + tl.arange(0, BM)
        live = row < rows
        ids = col
        active = True
    else:
        # Cu includes one anchor per request. H and the score matrix exclude them.
        row = tl.load(Cu + group) - group + tl.arange(0, BM)
        live = row < tl.load(Cu + group + 1) - group - 1
        ids = tl.load(Recent + group * 512 + col)
        active = tl.max(ids, 0) >= 0
        tile += TILES - 4
        col += (TILES - 4) * 128
    acc = tl.zeros((BM, 128), tl.float32)
    if active:
        for k in range(32):
            r = k * 64 + tl.arange(0, 64)
            a = tl.load(H + row[:, None] * 2048 + r[None, :], live[:, None], 0.)
            ptr = W + ids[:, None] * 2048 + r[None, :]
            w = tl.load(ptr) if Cu is None else tl.load(ptr, ids[:, None] >= 0, 0.)
            acc = tl.dot(a, tl.trans(w.to(tl.float32).to(tl.bfloat16)), acc)
    if Cu is None:
        x = acc * tl.load(S + ids)[None, :]
    else:
        scale = tl.load(S + ids, ids >= 0, 0.)
        x = tl.where(ids[None, :] >= 0, acc * scale[None, :], -float("inf"))
    x = x.to(tl.bfloat16)
    tl.store(X + row[:, None] * (TILES * 128) + col[None, :], x, live[:, None])
    tl.store(Peaks + row * TILES + tile, tl.max(x, 1), live)


@triton.jit
def _top16(x, col):
    # BF16 leaves the low 16 bits free for the inverted index within this selection.
    bits = x.to(tl.float32).to(tl.int32, bitcast=True)
    ordered = bits ^ ((bits >> 31) & 0x7fff0000)
    return 65535 - (tl.topk(ordered | (65535 - col), 16) & 65535)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["Cu"])
def _finish(X, Peaks, Recent, Cu, Unary, Ids, batch, TILES: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    part = tl.arange(0, WIDTH)
    peaks = tl.load(Peaks + row * TILES + part, part < TILES, -float("inf"))
    tiles = tl.sort(_top16(peaks, part))
    # An omitted tile has at least 16 words ahead of its best word.
    cols = tl.reshape(tiles[:, None] * 128 + tl.arange(0, 128)[None, :], (2048,))
    scores = X + row * (TILES * 128)
    # With 65536 base rows the recent columns no longer fit a 16-bit index.
    pick = _top16(tl.load(scores + cols), tl.arange(0, 2048))
    best = tl.gather(tiles, pick // 128, axis=0) * 128 + pick % 128
    offset = row * 16 + tl.arange(0, 16)
    tl.store(Unary + offset, tl.load(scores + best))
    # Reuse the same top-k kernel as the active batch grows and drains.
    req = 0
    for start in range(0, batch, 32):
        b = start + tl.arange(0, 32)
        ends = tl.load(Cu + b + 1, b < batch, 2147483647) - b - 1
        req += tl.sum((row >= ends).to(tl.int32), 0)
    local = best - (TILES - 4) * 128
    extra = tl.load(Recent + req * 512 + local, local >= 0, 0)
    tl.store(Ids + offset, tl.where(local < 0, best, extra))


def project_top16(hidden, weight, scale, recent, cu):
    rows = len(hidden)
    tiles = BASE_SIZE // 128 + 4
    scores = hidden.new_empty((rows, tiles * 128))
    peaks = hidden.new_empty((rows, tiles))
    bm = 16 if rows <= 16 else 32 if rows <= 32 else 64
    _project[(triton.cdiv(rows, bm), tiles - 4)](
        hidden, weight, scale, None, scores, peaks, None, rows, tiles, bm,
        num_warps=4 if bm <= 32 else 8, num_stages=3)
    _project[(len(recent), 4)](
        hidden, weight, scale, recent, scores, peaks, cu, rows, tiles, 16,
        num_warps=4, num_stages=3)
    unary = hidden.new_empty((rows, 16), dtype=torch.float32)
    ids = hidden.new_empty((rows, 16), dtype=torch.int64)
    _finish[(rows,)](scores, peaks, recent, cu, unary, ids, len(recent), tiles,
                     triton.next_power_of_2(tiles), num_warps=4)
    return unary, ids
