"""DFlash2 window inputs, ragged selector rows and greedy proposals."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["actual", "physical", "mask_token", "dummy"],
            do_not_specialize_on_alignment=["Cu", "Firsts"])
def _stage(Tables, Firsts, Cu, Tokens, Pages, Inputs, Positions, Locations, Starts, HeadRows, Anchors,
           actual, physical, mask_token, dummy, TOKEN_WIDTH: tl.constexpr, PAGE_WIDTH: tl.constexpr,
           BLOCK: tl.constexpr):
    req, j = tl.program_id(0), tl.arange(0, BLOCK)
    table = tl.load(Tables + req).to(tl.int64)
    first = tl.load(Firsts + req)
    begin, end = tl.load(Cu + req), tl.load(Cu + req + 1)
    anchor = tl.load(Tokens + table * TOKEN_WIDTH + first)
    row = begin + j
    live = row < end
    location = tl.load(Pages + table * PAGE_WIDTH + first + j, live, other=0)
    tl.store(Anchors + req, anchor)
    tl.store(Inputs + row, tl.where(j == 0, anchor, mask_token), live)
    tl.store(Positions + row, first + j, live)
    tl.store(Locations + row, location, live)
    tl.store(Starts + row, begin, live)
    # Removing the preceding anchors shifts the selected rows left by req.
    tl.store(HeadRows + row - req, row + 1, row + 1 < end)
    if req * BLOCK < physical - actual:
        pad = actual + req * BLOCK + j
        tl.store(Inputs + pad, mask_token, pad < physical)
        tl.store(Positions + pad, 0, pad < physical)
        tl.store(Locations + pad, dummy, pad < physical)
        tl.store(Starts + pad, pad, pad < physical)
        tl.store(HeadRows + pad - tl.num_programs(0), physical - 1, pad < physical)


def stage_many(tables, firsts, cu, tokens, pages, inputs, positions, locations, starts, head_rows,
               actual, physical, mask_token, dummy):
    anchors = inputs.new_empty(tables.shape)
    _stage[(tables.numel(),)](tables, firsts, cu, tokens, pages, inputs, positions, locations, starts,
                              head_rows, anchors, actual, physical, mask_token, dummy,
                              tokens.stride(0), pages.stride(0), 32, num_warps=1)
    return anchors


@triton.jit(do_not_specialize=["steps"])
def _pad(Source, Cu, Dest, steps, COLUMNS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    req, j = row // steps, row % steps
    source = tl.load(Cu + req) + j
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(Source + source * COLUMNS + col, (source < tl.load(Cu + req + 1)) & (col < COLUMNS),
                    other=0)
    tl.store(Dest + row * COLUMNS + col, value, col < COLUMNS)


def pad_rows(source, cu, steps):
    count, columns = cu.numel() - 1, source.shape[1]
    dest = source.new_empty((count, steps, columns))
    _pad[(triton.cdiv(columns, 1024), count * steps)](source, cu, dest, steps, columns, 1024)
    return dest


@triton.jit(do_not_specialize=["steps"], do_not_specialize_on_alignment=["Active", "Firsts"])
def _publish(Pool, Firsts, Active, Plan, Samples, Confidence, Tokens, steps,
             TOKEN_WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    req, j = tl.program_id(0), tl.arange(0, BLOCK)
    table = tl.load(Plan + req).to(tl.int64)
    length = tl.load(Plan + tl.num_programs(0) + req)
    sample = tl.load(Samples + req * steps + j, j < steps, other=0)
    tl.store(Tokens + req * (steps + 1) + j, sample, j <= steps)
    tl.store(Confidence + req * steps + j, 0., (j >= length) & (j < steps))
    live = j < length
    if Active is not None:
        live = live & (tl.load(Active + req) > 0)
    tl.store(Pool + table * TOKEN_WIDTH + tl.load(Firsts + req) + 1 + j, sample, live)


def publish_many(pool, batch, lengths, samples, confidence):
    from bigrabbit.engine.sample import make_device_tensor

    plan = make_device_tensor([r.table_idx for r in batch.reqs] + lengths, pool.dtype, pool.device)
    tokens = pool.new_empty((batch.size, samples.shape[1] + 1))
    _publish[(batch.size,)](pool, batch.query_starts_device, batch.query_lengths_device, plan, samples,
                            confidence, tokens, samples.shape[1], pool.stride(0), 32, num_warps=1)
    return tokens
