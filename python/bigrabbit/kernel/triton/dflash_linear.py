"""BF16 projection for a single eight-row draft block."""

import triton
import triton.language as tl
from torch.nn import functional as F


@triton.jit
def _linear8(X, W, Y, N: tl.constexpr, K: tl.constexpr):
    # Keep each K16 contiguous through the MMA. Joining two tiles can interleave adjacent K16s.
    m = tl.arange(0, 16)
    n = tl.program_id(0) * 8 + tl.arange(0, 8)
    k = tl.arange(0, 128)
    x = X + tl.arange(0, 8)[:, None] * K + k[None, :]
    w = W + n[:, None] * K + k[None, :]
    acc = tl.zeros((16, 8), tl.float32)
    for _ in range(K // 128):
        rows = tl.broadcast_to(tl.load(x)[None, :, :], (2, 8, 128))
        acc = tl.dot(tl.reshape(rows, (16, 128)), tl.trans(tl.load(w)), acc)
        x += 128
        w += 128
    tl.store(Y + m[:, None] * N + n[None, :], acc, m[:, None] < 8)


def linear8(x, weight):
    n, k = weight.shape
    if x.shape[0] != 8 or n % 8 or k % 128 or not x.is_contiguous() or not weight.is_contiguous():
        return F.linear(x, weight)
    out = x.new_empty((8, n))
    _linear8[(n // 8,)](x, weight, out, n, k, num_warps=1, num_stages=5)
    return out
