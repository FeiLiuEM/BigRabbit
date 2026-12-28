"""Gated RMS output of a short recurrent window."""

import triton
import triton.language as tl

from bigrabbit.utils.arch import is_sm90_supported


@triton.jit
def _gate128(X, Z, W, Y, stride_z, eps, launch_pdl: tl.constexpr):
    row = tl.program_id(0)
    k = tl.arange(0, 128)
    if launch_pdl:
        # The next projection may fetch its weights before this activation is ready.
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    z = tl.load(Z + (row // 32) * stride_z + (row % 32) * 128 + k).to(tl.float32)
    w = tl.load(W + k).to(tl.float32)
    x = tl.load(X + row * 128 + k).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / 128 + eps)
    tl.store(Y + row * 128 + k, x * inv * w * tl.sigmoid(z))


def gate128(x, z, weight, eps):
    out = x.new_empty(x.shape)
    _gate128[(len(x) * 32,)](x, z, weight, out, z.stride(0), eps, launch_pdl=is_sm90_supported(), num_warps=1)
    return out
