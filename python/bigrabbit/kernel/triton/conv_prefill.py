"""Causal width-four convolution with contiguous split outputs for a single prefill."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["length"])
def _conv_prefill(X, Weight, State, Slots, Initial, Out, length, row_stride, slot_stride,
                  WIDTH: tl.constexpr, KEY: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr):
    col = tl.program_id(0) * BD
    begin = tl.program_id(1) * BT
    d = col + tl.arange(0, BD)
    slot = tl.load(Slots).to(tl.int64)
    state = State + slot * slot_stride + d * 3
    prefix = ()
    for j in tl.static_range(3):
        if begin == 0:
            x = tl.load(state + j, tl.load(Initial), other=0.)
        else:
            x = tl.load(X + (begin - 3 + j).to(tl.int64) * row_stride + d)
        prefix += (x.to(tl.float32),)
    a, b, c = prefix
    w = ()
    for j in tl.static_range(4):
        w += (tl.load(Weight + d * 4 + j).to(tl.float32),)
    # Q, K and V are consumed separately, each in token-major order.
    base = tl.minimum(col // KEY, 2) * KEY
    width = tl.where(col < 2 * KEY, KEY, WIDTH - 2 * KEY)
    dst = Out + base.to(tl.int64) * length + d - base
    for j in tl.static_range(BT):
        t = (begin + j).to(tl.int64)
        x = tl.load(X + t * row_stride + d, t < length, other=0.).to(tl.float32)
        y = a * w[0] + b * w[1] + c * w[2] + x * w[3]
        tl.store(dst + t * width, tl.div_rn(y, 1. + libdevice.exp(-y)), t < length)
        a, b, c = b, c, x
    # Only the first tile consumes the old state, so it also publishes the tail.
    if begin == 0:
        for j in tl.static_range(3):
            tl.store(state + j, tl.load(X + (length.to(tl.int64) - 3 + j) * row_stride + d))


def conv_prefill(x, weight, states, slots, has_initial, key_width):
    rows, dim = x.shape
    out = x.new_empty(rows * dim)
    _conv_prefill[(dim // 128, triton.cdiv(rows, 16))](
        x, weight, states, slots, has_initial, out, rows, x.stride(0), states.stride(0),
        dim, key_width, 16, 128, num_warps=4)
    size = rows * key_width
    return tuple(part.view(rows, -1) for part in out.split((size, size, out.numel() - 2 * size)))
