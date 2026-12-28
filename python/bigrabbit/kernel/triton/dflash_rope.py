"""DFlash2 BF16 head normalization and rotary embedding."""

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _angles(POS, FREQ, COS, SIN, stride):
    row = tl.program_id(0)
    cols = tl.arange(0, 64)
    angle = tl.load(POS + row * stride).to(tl.float32) * tl.load(FREQ + cols)
    tl.store(COS + row * 64 + cols, libdevice.cos(angle))
    tl.store(SIN + row * 64 + cols, libdevice.sin(angle))


def packed_rotary(positions, inv_freq, dtype):
    cos, sin = positions.new_empty((2, len(positions), 1, 64), dtype=dtype).unbind()
    _angles[(len(positions),)](positions, inv_freq, cos, sin, positions.stride(0), num_warps=2)
    return cos, sin


@triton.jit
def _norm_rope(X, WQ, WK, COS, SIN, NQ: tl.constexpr, HEADS: tl.constexpr, STRIDE, EPS: tl.constexpr):
    head = tl.program_id(0)
    token = head // HEADS
    W = tl.where(head % HEADS < NQ, WQ, WK)
    cols = tl.arange(0, 128)
    src = X + token * STRIDE + (head % HEADS) * 128 + cols
    x = tl.load(src).to(tl.float32)
    w = tl.load(W + cols).to(tl.float32)
    # Match the CUDA RMSNorm reduction and its cast before scaling.
    inv = tl.math.rsqrt(tl.sum(x * x, axis=0) / 128 + EPS)
    y = ((x * inv).to(tl.bfloat16).to(tl.float32) * w).to(tl.bfloat16)
    a, b = tl.split(tl.trans(tl.reshape(y, (2, 64))))
    angle = token * 64 + tl.arange(0, 64)
    cos, sin = tl.load(COS + angle), tl.load(SIN + angle)
    rotated = tl.join(a * cos - b * sin, b * cos + a * sin)
    tl.store(src, tl.reshape(tl.trans(rotated), (128,)))


def norm_rope_(qkv, wq, wk, eps, q_heads, rotary):
    """Normalize and rotate Q and K in packed [tokens, Q + 2*KV, 128] BF16 rows."""
    rows, heads, _ = qkv.shape
    active = (heads + q_heads) // 2
    _norm_rope[(rows * active,)](
        qkv, wq, wk, *rotary, q_heads, active, qkv.stride(0), eps,
        num_warps=4, num_stages=1, enable_fp_fusion=False,
    )
