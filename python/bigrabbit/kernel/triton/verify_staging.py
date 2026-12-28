"""Copy live verification rows and initialize the captured graph's padding."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["table", "dummy"])
def stage_single_table(Count, Dst, table, dummy, CAPACITY: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = i < tl.maximum(1, tl.load(Count))
    tl.store(Dst + i, tl.where(live, table, dummy), i < CAPACITY)


@triton.jit(do_not_specialize=["rows", "physical", "stride"],
            do_not_specialize_on_alignment=["Ids", "Loc", "Count"])
def stage_inputs_kernel(Ids, Pos, Loc, Axes, Count, Dummy, DstIds, DstPos, DstLoc, DstAxes, DstCount,
                        rows, physical, stride, CAPACITY: tl.constexpr, BLOCK: tl.constexpr):
    part = tl.program_id(0)
    if part == 0:
        tl.store(DstCount, rows if Count is None else tl.load(Count))
    i = part * BLOCK + tl.arange(0, BLOCK)
    src, dst = i < rows, i < physical
    tl.store(DstIds + i, tl.load(Ids + i, src, other=0), dst)
    tl.store(DstPos + i, tl.load(Pos + i, src, other=0), dst)
    tl.store(DstLoc + i, tl.load(Loc + i, src, other=tl.load(Dummy)), dst)
    if Axes is not None:
        for k in tl.static_range(3):
            tl.store(DstAxes + k * CAPACITY + i, tl.load(Axes + k * stride + i, src, other=0), dst)


@triton.jit(do_not_specialize=["slot", "record", "rows"])
def _single_state(Positions, Cu, Slots, RecordRows, Columns, slot, record, rows,
                  SINK: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    live = i < tl.load(Cu + 1)
    pos = tl.load(Positions + i, live, other=0)
    tl.store(Slots, slot)
    tl.store(Slots + 1, record)
    tl.store(RecordRows + i, tl.where(live, record, 0), i < rows)
    tl.store(Columns + i, tl.where(live, pos % SINK, SINK), i < rows)


def single_state(positions, cu, slot, record, width):
    import torch

    rows = positions.numel()
    slots = positions.new_empty(2)
    records, columns = positions.new_empty((2, rows), dtype=torch.int64)
    _single_state[(1,)](positions, cu, slots, records, columns, slot, record, rows, width,
                        max(32, triton.next_power_of_2(rows)), num_warps=1)
    return slots[:1], slots[1:], (records, columns)


@triton.jit(do_not_specialize=["requests", "rows", "slots", "physical"],
            do_not_specialize_on_alignment=["Records", "Column"])
def stage_records_kernel(Cu, Slots, Records, Row, Column, DstCu, DstSlots, DstRecords, DstRow, DstColumn,
                         requests, rows, slots, physical, PAD: tl.constexpr, SINK: tl.constexpr,
                         BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(DstCu + i, tl.load(Cu + tl.minimum(i, requests)), i <= slots)
    tl.store(DstSlots + i, tl.load(Slots + i, i < requests, other=PAD), i < slots)
    tl.store(DstRecords + i, tl.load(Records + i, i < requests, other=-1), i < slots)
    if Row is not None:
        tl.store(DstRow + i, tl.load(Row + i, i < rows, other=0), i < physical)
        tl.store(DstColumn + i, tl.load(Column + i, i < rows, other=SINK), i < physical)
