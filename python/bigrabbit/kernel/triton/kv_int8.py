"""INT8 K/V store: the ``quant.kv`` codec and the scatter into the paged pool in one kernel; and
its inverse, which gathers the histories of a prefill chunk."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from bigrabbit.quant.kv import INT8_MAX


@triton.jit
def _quantize_row(x, x_stride, cache, cache_stride, scales, scale_stride, row, slot,
                  QMAX: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr, BLOCK_H: tl.constexpr):
    heads = tl.arange(0, BLOCK_H)
    dims = tl.arange(0, DIM)
    mask = heads < HEADS
    v = tl.load(x + row * x_stride + heads[:, None] * DIM + dims[None, :],
                mask[:, None], other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(v), axis=1)
    # IEEE division and round-half-even reproduce the torch codec byte for byte.
    scale = tl.where(amax == 0, 1.0, libdevice.div_rn(amax, QMAX)).to(tl.bfloat16)
    q = libdevice.rint(libdevice.div_rn(v, scale.to(tl.float32)[:, None]))
    q = tl.clamp(q, -QMAX, QMAX).to(tl.int8)
    tl.store(cache + slot * cache_stride + heads[:, None] * DIM + dims[None, :], q, mask[:, None])
    tl.store(scales + slot * scale_stride + heads, scale, mask)


@triton.jit
def _store_kv_int8_kernel(k, v, slots, k_cache, v_cache, k_scale, v_scale, k_stride, v_stride,
                          cache_stride, scale_stride, QMAX: tl.constexpr, HEADS: tl.constexpr,
                          DIM: tl.constexpr, BLOCK_H: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + row).to(tl.int64)
    _quantize_row(k, k_stride, k_cache, cache_stride, k_scale, scale_stride, row, slot,
                  QMAX, HEADS, DIM, BLOCK_H)
    _quantize_row(v, v_stride, v_cache, cache_stride, v_scale, scale_stride, row, slot,
                  QMAX, HEADS, DIM, BLOCK_H)


def store_kv_int8(k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, k_cache: torch.Tensor,
                  v_cache: torch.Tensor, k_scale: torch.Tensor, v_scale: torch.Tensor) -> None:
    """``k``/``v [rows, heads * dim]`` quantized into token rows ``out_loc`` of the int8
    ``k_cache``/``v_cache [tokens, heads, dim]`` and the bf16 ``k_scale``/``v_scale
    [tokens, heads]``."""
    _, heads, dim = k_cache.shape
    assert k_cache.stride(1) == dim and k_cache.stride(2) == 1 and k_scale.stride(1) == 1
    assert v_cache.stride() == k_cache.stride() and v_scale.stride() == k_scale.stride()
    assert k.stride(1) == 1 and v.stride(1) == 1
    _store_kv_int8_kernel[(out_loc.numel(),)](
        k, v, out_loc, k_cache, v_cache, k_scale, v_scale, k.stride(0), v.stride(0),
        k_cache.stride(0), k_scale.stride(0), QMAX=INT8_MAX, HEADS=heads, DIM=dim,
        BLOCK_H=triton.next_power_of_2(heads), num_warps=4)


@triton.jit
def _restore_kv_int8_kernel(k_cache, v_cache, k_scale, v_scale, indptr, slots, prefix_lens, k_out, v_out,
                            cache_stride, scale_stride, out_stride, DIM: tl.constexpr,
                            BLOCK: tl.constexpr, WINDOW: tl.constexpr):
    request = tl.program_id(0)
    head = tl.program_id(2)
    rows = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    prefix = tl.load(prefix_lens + request)
    needed = rows < prefix
    if WINDOW > 0:
        needed = needed & (tl.program_id(1) * BLOCK + BLOCK > prefix - WINDOW + 1)
    if tl.max(needed.to(tl.int32), axis=0) > 0:
        out = tl.load(indptr + request) + rows
        slot = tl.load(slots + out, mask=needed, other=0).to(tl.int64)
        dims = tl.arange(0, DIM)[None, :]
        source = slot[:, None] * cache_stride + head * DIM + dims
        target = out.to(tl.int64)[:, None] * out_stride + head * DIM + dims
        scale = slot * scale_stride + head
        k = tl.load(k_cache + source, mask=needed[:, None], other=0).to(tl.float32)
        k = k * tl.load(k_scale + scale, mask=needed, other=0.0).to(tl.float32)[:, None]
        tl.store(k_out + target, k.to(k_out.dtype.element_ty), mask=needed[:, None])
        v = tl.load(v_cache + source, mask=needed[:, None], other=0).to(tl.float32)
        v = v * tl.load(v_scale + scale, mask=needed, other=0.0).to(tl.float32)[:, None]
        tl.store(v_out + target, v.to(v_out.dtype.element_ty), mask=needed[:, None])


def restore_kv_int8(k_cache: torch.Tensor, v_cache: torch.Tensor, k_scale: torch.Tensor, v_scale: torch.Tensor,
                    indptr: torch.Tensor, slots: torch.Tensor, prefix_lens: torch.Tensor, max_len: int,
                    k_out: torch.Tensor, v_out: torch.Tensor, window: int | None) -> None:
    """Row ``i < prefix_lens[r]`` of request ``r`` is token row ``slots[indptr[r] + i]`` of the cache
    (shapes as in ``store_kv_int8``); it lands in row ``indptr[r] + i`` of ``k_out``/``v_out``. Rows
    in blocks of 64 that no later query reaches through ``window`` are left out."""
    _, heads, dim = k_cache.shape
    _restore_kv_int8_kernel[(prefix_lens.numel(), triton.cdiv(max_len, 64), heads)](
        k_cache, v_cache, k_scale, v_scale, indptr, slots, prefix_lens, k_out, v_out,
        k_cache.stride(0), k_scale.stride(0), k_out.stride(0), DIM=dim, BLOCK=64, WINDOW=window or 0,
        num_warps=4)


__all__ = ["restore_kv_int8", "store_kv_int8"]
