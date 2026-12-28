# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/modules/l2norm.py
# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

from typing import Optional

import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.experimental import gluon
import triton.experimental.gluon.language as gl

from bigrabbit.kernel.fla.utils import input_guard
from bigrabbit.utils.arch import is_arch_supported

BT_LIST = [8, 16, 32, 64, 128]


# @triton.autotune(
#     configs=[
#         triton.Config({}, num_warps=num_warps) for num_warps in [1, 2, 4, 8, 16, 32]
#     ],
#     key=["D"],
# )
@triton.jit
def l2norm_fwd_kernel1(
    x,
    y,
    D,
    BD: tl.constexpr,
    eps,
):
    i_t = tl.program_id(0)
    x += i_t * D
    y += i_t * D
    # Compute mean and variance
    cols = tl.arange(0, BD)
    mask = cols < D
    b_x = tl.load(x + cols, mask=mask, other=0.0).to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=0)
    b_rstd = 1 / tl.sqrt(b_var + eps)
    # tl.store(Rstd + i_t, rstd)
    # Normalize and apply linear transformation
    b_y = b_x * b_rstd
    tl.store(y + cols, b_y, mask=mask)


# @triton.autotune(
#     configs=[
#         triton.Config({"BT": BT}, num_warps=num_warps)
#         for num_warps in [1, 2, 4, 8, 16]
#         for BT in BT_LIST
#     ],
#     key=["D", "NB"],
# )
@triton.jit(do_not_specialize=["T"])
def l2norm_fwd_kernel(
    x,
    y,
    eps,
    T,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    i_t = tl.program_id(0)
    p_x = tl.make_block_ptr(x, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
    b_x = tl.load(p_x, boundary_check=(0, 1)).to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=1)
    b_y = b_x / tl.sqrt(b_var + eps)[:, None]
    p_y = tl.make_block_ptr(y, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
    tl.store(p_y, b_y.to(p_y.dtype.element_ty), boundary_check=(0, 1))


def l2norm_fwd(
    x: torch.Tensor, eps: float = 1e-6, output_dtype: Optional[torch.dtype] = None
):
    x_shape_og = x.shape
    x = x.view(-1, x.shape[-1])
    # allocate output
    if output_dtype is None:
        y = torch.empty_like(x)
    else:
        y = torch.empty_like(x, dtype=output_dtype)
    assert y.stride(-1) == 1
    T, D = x.shape[0], x.shape[-1]
    # rstd = torch.empty((T,), dtype=torch.float32, device=x.device)
    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BD = min(MAX_FUSED_SIZE, triton.next_power_of_2(D))
    if D > BD:
        raise RuntimeError("This layer doesn't support feature dim >= 64KB.")

    if D <= 512:

        def grid(meta):
            return (triton.cdiv(T, meta["BT"]),)

        l2norm_fwd_kernel[grid](
            x,
            y,
            eps,
            T=T,
            D=D,
            BD=BD,
            BT=16,
            num_warps=8,
            num_stages=3,
        )
    else:
        l2norm_fwd_kernel1[(T,)](
            x,
            y,
            eps=eps,
            D=D,
            BD=BD,
            num_warps=8,
            num_stages=3,
        )

    return y.view(x_shape_og)


@gluon.jit
def _norm_from_conv(q, k, qo, ko, eps, T, H: gl.constexpr):
    # Read along tokens, then use the same eight adjacent channels per lane
    # and 16-lane reduction as l2norm_fwd_kernel on contiguous BF16 heads.
    src: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [1, 8], [0, 1])
    dst: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [8, 1], [1, 0])
    h = gl.program_id(1)
    x = gl.where(h < H, q, k)
    y = gl.where(h < H, qo, ko)
    first = gl.program_id(0) * 32
    t = first + gl.arange(0, 32, layout=gl.SliceLayout(1, src))
    d = h % H * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, src))
    data = gl.load(x + d[None, :].to(gl.int64) * T + t[:, None], t[:, None] < T, 0.)
    data = gl.convert_layout(data, dst).to(gl.float32)
    result = data / gl.sqrt(gl.sum(data * data, axis=1) + eps)[:, None]
    t = first + gl.arange(0, 32, layout=gl.SliceLayout(1, dst))
    d = h % H * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, dst))
    gl.store(y + t[:, None].to(gl.int64) * H * 128 + d[None, :], result, t[:, None] < T)


def is_conv_layout(x: torch.Tensor) -> bool:
    """The convolution packs [head, channel, token] behind a [1, T, H, 128] view."""
    return (x.stride(1) == 1 and x.shape[1] > 1 and x.shape[0] == 1 and x.shape[-1] == 128
            and x.dtype == torch.bfloat16 and x.is_cuda and is_arch_supported(8)
            and x.permute(0, 2, 3, 1).is_contiguous())


def l2norm_qk(q: torch.Tensor, k: torch.Tensor):
    if is_conv_layout(q) and k.shape == q.shape and k.stride() == q.stride() and k.dtype == q.dtype:
        t, h = q.shape[1:3]
        qo, ko = q.new_empty(q.shape), k.new_empty(k.shape)
        _norm_from_conv[(triton.cdiv(t, 32), 2 * h)](q, k, qo, ko, 1e-6, t, h, num_warps=8)
        return qo, ko
    return l2norm_fwd(q.contiguous()), l2norm_fwd(k.contiguous())


class L2NormFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    def forward(ctx, x, eps=1e-6, output_dtype=None):
        return l2norm_fwd(x, eps, output_dtype)


def l2norm(
    x: torch.Tensor, eps: float = 1e-6, output_dtype: Optional[torch.dtype] = None
) -> torch.Tensor:
    return L2NormFunction.apply(x, eps, output_dtype)


l2_norm = l2norm


class L2Norm(nn.Module):

    def __init__(self, eps: float = 1e-6, output_dtype: Optional[torch.dtype] = None):
        super().__init__()
        self.eps = eps
        self.output_dtype = output_dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return l2norm(x, self.eps, self.output_dtype)
