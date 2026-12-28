"""Addresses of the verified MTP prefix after acceptance or stop rollback."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows", "scratch"], do_not_specialize_on_alignment=["Tables", "Slots"])
def mtp_verify_layout_kernel(Positions, Locations, Requests, Cu, Tables, Slots, Retained,
                             Logical, Out, Cmp, Ring, rows, scratch, dummy,
                             RATIO: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = row < rows
    req = tl.load(Requests + row, valid, other=0)
    pos = tl.load(Positions + row, valid, other=0)
    loc = tl.load(Locations + row, valid, other=0)
    first = tl.load(Cu + req, valid, other=0)
    end = first + tl.load(Retained + req, valid, other=0)
    table = tl.load(Tables + req, valid, other=0)
    slot = tl.load(Slots + req, valid, other=0)
    active = (row < end) & (pos >= 1)
    logical = tl.maximum(pos - 1, 0)
    offset = logical % RATIO
    cmp = tl.where(offset == RATIO - 1, loc // RATIO, scratch + table)
    tl.store(Logical + row, logical, valid)
    tl.store(Out + row, tl.where(active, loc, dummy), valid)
    tl.store(Cmp + row, tl.where(active, cmp, -1), valid)
    tl.store(Ring + row, tl.where(active & (row >= end - RATIO), slot * RATIO + offset, -1), valid)
