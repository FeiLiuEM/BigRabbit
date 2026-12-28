"""Short BF16 projections with ordered accumulation of the original K slices."""

import triton
import triton.language as tl


@triton.jit
def project_2048(X, W, Y, M: tl.constexpr, N: tl.constexpr, SPLITS: tl.constexpr):
    ROWS: tl.constexpr = 4 if M <= 4 else 8
    m = tl.arange(0, ROWS)
    n = tl.program_id(0) * 8 + tl.arange(0, 8)
    k = tl.arange(0, SPLITS)[:, None, None] * (2048 // SPLITS) + tl.arange(0, 128)[None, None, :]
    x = X + m[None, :, None] * 2048 + k
    w = W + n[None, :, None] * 2048 + k
    acc = tl.zeros((SPLITS, 16, 8), tl.float32)
    for _ in range(16 // SPLITS):
        a = tl.load(x, m[None, :, None] < M, other=0.)
        rows = tl.broadcast_to(a[:, None, :, :], (SPLITS, 16 // ROWS, ROWS, 128))
        acc = tl.dot(tl.reshape(rows, (SPLITS, 16, 128)), tl.trans(tl.load(w), 0, 2, 1), acc)
        x += 128
        w += 128
    # Match the BF16 projection's split workspace before reducing the slices.
    if Y.dtype.element_ty == tl.bfloat16:
        acc = acc.to(tl.bfloat16).to(tl.float32)
    # Peel each K slice in order. The compiler shares the split tree across iterations.
    for part in tl.static_range(SPLITS):
        v = tl.trans(acc, 1, 2, 0)
        for bit in tl.static_range(SPLITS.bit_length() - 1):
            v = tl.split(tl.reshape(v, (16, 8, SPLITS >> (bit + 1), 2)))[(part >> bit) & 1]
        value = tl.reshape(v, (16, 8))
        if part == 0:
            total = value
        else:
            total += value
    i = tl.arange(0, 16)
    tl.store(Y + i[:, None] * N + n[None, :], total, i[:, None] < M)
