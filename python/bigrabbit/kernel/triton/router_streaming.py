"""Select experts without building the unused, row-count-dependent sparse bitmatrix."""

import torch
import triton
import triton.language as tl

from .bf16_projection import project_2048

try:
    from triton_kernels.topk_details._topk_forward import streaming_topk
except ImportError:
    streaming_topk = None


def router_scores(x, weight):
    arch = torch.cuda.get_device_capability(x.device) if torch.version.cuda else None
    if not (arch in ((8, 9), (12, 0)) and x.dtype == weight.dtype == torch.bfloat16
            and 2 <= len(x) <= 8 and x.shape[1] == 2048 and weight.shape == (272, 2048)
            and x.device == weight.device and x.is_contiguous() and weight.is_contiguous()):
        return torch.mm(x, weight.T, out_dtype=torch.float32)
    out = x.new_empty((len(x), 272), dtype=torch.float32)
    # Match the 272-row FP32 GEMM partitions on Ada and Blackwell.
    splits = 1 if len(x) <= 3 else 16 if arch == (8, 9) and len(x) == 4 else 8
    project_2048[(34,)](x, weight, out, len(x), 272, splits, num_warps=splits, num_stages=5 if splits == 1 else 2)
    return out


@triton.jit
def _select8(logits, stride, row):
    cols = tl.arange(0, 256)
    bits = tl.load(logits + row * stride + cols).to(tl.uint32, bitcast=True)
    keys = bits ^ ((bits.to(tl.int32) >> 31).to(tl.uint32) | 0x80000000)
    peak = tl.max(keys, 0)
    gap = peak - keys
    # Store exact distances from the peak in 24 bits, with 8 bits for tied expert IDs.
    rank = tl.where(gap < 0xffffff, ((0xffffff - gap) << 8) | (255 - cols).to(tl.uint32), 0)
    picked = tl.full((8,), 0, tl.uint32)
    for j in tl.static_range(8):
        best = tl.max(rank, 0)
        rank = tl.where(rank == best, 0, rank)
        item = ((best ^ 255) << 24) | (best >> 8)
        picked = tl.where(tl.arange(0, 8) == j, item, picked)
    if best == 0:
        # The exact top eight span a wider interval. Use the original full-width keys.
        values, indices = streaming_topk(logits, stride, 256, row + tl.arange(0, 1),
                                         tl.full((1, 1), True, tl.int1), 256, 8, 256)
        return tl.reshape(values, (8,)), tl.reshape(indices, (8,)).to(tl.int32)
    picked = tl.sort(picked)
    key = peak - (0xffffff - (picked & 0xffffff))
    raw = key ^ tl.where(key >> 31 == 0, 0xffffffff, 0x80000000).to(tl.uint32)
    return raw.to(tl.float32, bitcast=True), (picked >> 24).to(tl.int32)


@triton.jit
def _route_kernel(logits, weights, ids, stride, experts, valid_rows,
                  PADDED: tl.constexpr, K: tl.constexpr, RENORM: tl.constexpr, TILE: tl.constexpr,
                  SELECT8: tl.constexpr):
    row = tl.program_id(0) + tl.arange(0, 1)
    if valid_rows is not None:
        valid = row[:, None] < tl.load(valid_rows)
    if SELECT8:
        values, indices = _select8(logits, stride, tl.program_id(0))
        if RENORM:
            # Keep the original two sums of four consecutive terms in expert order.
            numer = tl.exp(values - tl.max(values, 0))
            even, odd = tl.split(tl.reshape(numer, (2, 2, 2)))
            a, c = tl.split(even)
            b, d = tl.split(odd)
            values = tl.fdiv(numer, tl.sum(a + b + c + d, 0))
        values, indices = values[None, :], indices[None, :]
    else:
        live = tl.full((1, 1), True, tl.int1)
        values, indices = streaming_topk(logits, stride, experts, row, live, PADDED, K, TILE)
        if RENORM:
            values = tl.softmax(values, dim=1, keep_dims=True)
    offset = row[:, None] * K + tl.arange(0, K)[None, :]
    tl.store(weights + offset, values)
    if valid_rows is not None:
        indices = tl.where(valid, indices.to(tl.int32), -1)
    tl.store(ids + offset, indices)


def streaming_router(logits: torch.Tensor, topk: int, renormalize: bool, valid_rows=None):
    logits = logits.float()
    if not renormalize:
        logits = torch.softmax(logits, dim=-1)
    if streaming_topk is None:
        from triton_kernels.topk import topk as select

        result = select(logits, topk, apply_softmax=renormalize)
        weights, ids = (result.vals, result.indx) if hasattr(result, "vals") else result[:2]
        ids = ids.int()
        if valid_rows is not None:
            ids[torch.arange(ids.shape[0], device=ids.device) >= valid_rows] = -1
        return weights, ids
    rows, experts = logits.shape
    assert experts < 32768
    weights = logits.new_empty((rows, topk))
    ids = logits.new_empty((rows, topk), dtype=torch.int32)
    # One warp selects a row in parallel with the other rows. A 256-expert row needs no merges.
    tile = 256
    _route_kernel[(rows,)](
        logits, weights, ids, logits.stride(0), experts, valid_rows,
        triton.cdiv(experts, tile) * tile, topk, renormalize, tile,
        experts == 256 and topk == 8 and logits.stride(0) % 16 == 0 and logits.data_ptr() % 16 == 0,
        num_warps=1,
    )
    return weights, ids
