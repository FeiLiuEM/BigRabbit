"""A single verification request's page addresses and captured QSA write plan."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["table", "rows", "stride"])
def _metadata(Pages, Starts, Cu, Packed, table, rows, stride,
              PAGE: tl.constexpr, COLUMNS: tl.constexpr, BLOCK: tl.constexpr):
    part = tl.program_id(0)
    if part == 0:
        tl.store(Packed, rows - 1)
        tl.store(Packed + 1, tl.load(Starts) + tl.load(Cu + 1))
        tl.store(Packed + 2, table)
    i = part * BLOCK + tl.arange(0, BLOCK)
    tl.store(Packed + 3 + i, 0, i < rows)
    loc = tl.load(Pages + i * stride, i < COLUMNS, other=0)
    page = loc // PAGE - (loc % PAGE < 0).to(tl.int32)
    tl.store(Packed + 3 + rows + i, page, i < COLUMNS)


def single_metadata(batch, pages, stride, page_size, columns):
    req = batch.reqs[0]
    rows = req.extend_len
    packed = batch.positions.new_empty(3 + rows + columns)
    _metadata[(triton.cdiv(max(rows, columns), 128),)](
        pages, batch.query_starts_device, batch.query_indptr_device, packed,
        req.table_idx, rows, stride, page_size, columns, 128)
    return packed.split((1, 1, 1, rows, columns))


@triton.jit(do_not_specialize=["rows", "scratch"],
            do_not_specialize_on_alignment=["Positions", "Locations", "Pages", "Slots"])
def _stage(Positions, Locations, Slots, Cu, Length, Table, Pages, DstCu, DstLength,
           DstTable, DstPages, DstRequests, DstCmp, DstRing, rows, scratch,
           CAPACITY: tl.constexpr, COLUMNS: tl.constexpr, RATIO: tl.constexpr, BLOCK: tl.constexpr):
    part = tl.program_id(0)
    i = part * BLOCK + tl.arange(0, BLOCK)
    tl.store(DstPages + i, tl.load(Pages + i, i < COLUMNS, other=0), i < COLUMNS)
    if part * BLOCK < CAPACITY:
        count = tl.load(Cu + 1)
        table = tl.load(Table)
        if part == 0:
            tl.store(DstCu, 0)
            tl.store(DstCu + 1, count)
            tl.store(DstTable, table)
            tl.store(DstLength, tl.load(Length))
        live = i < count
        loc = tl.load(Locations + i, live, other=0)
        offset = tl.load(Positions + i, live, other=0) % RATIO
        cmp = tl.where(offset == RATIO - 1, loc // RATIO, scratch + table)
        # Before the width reaches the host, match the slice it will replay.
        width = tl.maximum(1, count) if rows is None else rows
        cmp = tl.where(live, cmp, tl.where(i < width, -1, scratch))
        ring = tl.where(live & (i >= count - RATIO), tl.load(Slots) * RATIO + offset, -1)
        tl.store(DstRequests + i, 0, i < CAPACITY)
        tl.store(DstCmp + i, cmp, i < CAPACITY)
        tl.store(DstRing + i, ring, i < CAPACITY)


def stage_single(md, locations, static, scratch, ratio, *, trim_to_count=False):
    capacity, columns = static["token_to_req"].numel(), md.block_table.shape[1]
    rows = md.positions.numel()
    _stage[(triton.cdiv(max(capacity, columns), 128),)](
        md.positions, locations, md.state_slots, md.cu_seqlens, md.seq_lens, md.table_idx,
        md.block_table, static["cu_seqlens"], static["seq_lens"], static["table_idx"],
        static["block_table"], static["token_to_req"], static["cmp_rows"], static["ring_rows"],
        None if trim_to_count else rows, scratch, capacity, columns, ratio, 128)
    for name in ("token_to_req", "cmp_rows", "ring_rows"):
        setattr(md, name, static[name][:rows])
    for name in ("table_idx", "seq_lens", "block_table"):
        setattr(md, name, static[name][:1])
    md.cu_seqlens = static["cu_seqlens"][:2]
