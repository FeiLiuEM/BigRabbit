"""Stop DFlash2 verification where the calibrated prefix becomes unlikely."""

# Adapted from Basalt and Basalt-Ada (MIT), Copyright (c) 2026 Jesús Gulfo.
# See third_party/licenses/Basalt-LICENSE.txt and NOTICE.

import triton
import triton.language as tl

from bigrabbit.utils.arch import is_sm90_supported


@triton.jit
def _gate(Scores, rows, WIDTH: tl.constexpr, SCALE: tl.constexpr):
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    cutoff = tl.full((), 0.35, tl.float32) * SCALE
    joint = tl.full((32,), 1.0, tl.float32)
    for i in tl.static_range(WIDTH):
        ptr = Scores + row * WIDTH + i
        p = tl.load(ptr, row < rows, other=0.0)
        chance = tl.where(p >= 0.30, 0.32, 0.12)
        chance = tl.where(p >= 0.50, 0.50, chance)
        chance = tl.where(p >= 0.70, 0.64, chance)
        chance = tl.where(p >= 0.80, 0.75, chance)
        chance = tl.where(p >= 0.90, 0.85, chance)
        chance = tl.where(p >= 0.95, 0.93, chance)
        chance = tl.where(p >= 0.99, 0.99, chance)
        joint *= chance
        tl.store(ptr, tl.where(joint >= cutoff, p, 0.0), row < rows)


def gate_prefix(confidence):
    rows, width = confidence.shape
    # A single request reuses the same weights across its extra verification rows.
    if rows == 1:
        scale = 0.25 if is_sm90_supported() else 0.5
    else:
        scale = 0.7 if is_sm90_supported() else 1.0
    _gate[(triton.cdiv(rows, 32),)](confidence, rows, width, scale, num_warps=1)


@triton.jit
def _trim(Scores, Starts, Active, Plan, size, width, B: tl.constexpr, W: tl.constexpr):
    row = tl.arange(0, B)
    valid = row < size
    cap = tl.load(Plan + row, valid, 0)
    limit = tl.load(Plan + size + row, valid, 0)
    cap = tl.minimum(cap, limit - tl.load(Starts + row, valid, 0) - 2)
    if Active is not None:
        cap = tl.where(tl.load(Active + row, valid, 0) > 0, cap, 0)
    depth = tl.arange(0, W)[:, None]
    ptr = Scores + row[None, :] * width + depth
    live = tl.load(ptr, depth < cap[None, :], 0.0) > 0
    order = tl.reshape(live, (W * B,))
    # Inactive requests still occupy one physical row.
    total = size + tl.sum(order.to(tl.int32), 0)
    n = tl.load(Plan + 2 * size)
    j = tl.arange(0, 64)
    shapes = tl.load(Plan + 2 * size + 1 + j, j < n, 0)
    lower = tl.max(tl.where(shapes <= total, shapes, 0), 0)
    if (total > lower) & (total <= tl.max(shapes, 0)) & (4 * (total - lower) <= size):
        rank = tl.reshape(tl.cumsum(order.to(tl.int32), 0), (W, B))
        tl.store(ptr, 0.0, live & (rank > lower - size))


def trim_prefix(confidence, starts, active, lengths, limits, shapes):
    import torch
    from bigrabbit.engine.sample import make_device_tensor

    size, width = confidence.shape
    plan = make_device_tensor([*lengths, *limits, len(shapes), *shapes], torch.int32, confidence.device)
    _trim[(1,)](confidence, starts, active, plan, size, width,
                triton.next_power_of_2(size), triton.next_power_of_2(width), num_warps=1)
