"""Expand per-request speculative metadata into fixed graph buffers; the greedy draft tail and
the greedy commit (acceptance, EOS, retained tokens, the MTP history's input rows and tails)."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize_on_alignment=["Start", "Terminal", "Anchor"])
def single_cursor(Start, Terminal, Anchor, Packed):
    live = (tl.load(Terminal) == 0).to(tl.int32)
    tl.store(Packed, tl.load(Start))
    tl.store(Packed + 1, live)
    tl.store(Packed + 2, 0)
    tl.store(Packed + 3, live)
    tl.store(Packed + 4, tl.load(Anchor))


@triton.jit
def query_layout_kernel(Starts, Cu, Tables, Tokens, Pages, Positions, Inputs, Out, Requests,
                        TableRows, TOKEN_WIDTH: tl.constexpr, PAGE_WIDTH: tl.constexpr,
                        BLOCK: tl.constexpr):
    req = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    first, end = tl.load(Cu + req), tl.load(Cu + req + 1)
    row = first + j
    active = row < end
    position = tl.load(Starts + req) + j
    table = tl.load(Tables + req).to(tl.int64)
    token = tl.load(Tokens + table * TOKEN_WIDTH + position, active, other=0)
    location = tl.load(Pages + table * PAGE_WIDTH + position, active, other=0)
    tl.store(Positions + row, position, active)
    tl.store(Inputs + row, token, active)
    tl.store(Out + row, location, active)
    tl.store(Requests + row, req, active)
    tl.store(TableRows + row, table, active)


@triton.jit(do_not_specialize=["TOKEN_STRIDE"], do_not_specialize_on_alignment=["Tables", "Counts"])
def store_tokens_kernel(Pool, Tables, Firsts, Tokens, Counts, WIDTH: tl.constexpr,
                        TOKEN_STRIDE, BLOCK: tl.constexpr, INDIRECT: tl.constexpr = False):
    if INDIRECT:
        Pool = tl.load(Pool).to(tl.pointer_type(tl.int32))
    req = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    active = j < tl.load(Counts + req)
    table = tl.load(Tables + req).to(tl.int64)
    position = tl.load(Firsts + req) + 1 + j
    token = tl.load(Tokens + req * TOKEN_STRIDE + j, active, other=0)
    tl.store(Pool + table * WIDTH + position, token, active)


def prepare_query_kernels(tokens, pages, steps: int) -> None:
    """The eager draft and verify metadata launches sit outside the captured model."""
    # Zero-length rows prepare the CUDA launchers too, without reading or writing a token.
    i32 = tokens.new_zeros(2)
    i64 = i32.long()
    for shift in range(steps.bit_length() + 1):
        block = 1 << shift
        query_layout_kernel[(1,)](
            i32, i32, i32, tokens, pages, i32, i32, i32, i64, i64,
            tokens.shape[1], pages.shape[1], block)
        for tables in (i32, i64):  # draft and commit
            store_tokens_kernel[(1,)](tokens, tables, i32, i32, i32, tokens.shape[1], block, block)


@triton.jit
def verify_layout_kernel(Cu, ScratchCu, Live, Scratch, Rows, Write, Dst, Start,
                         WIDTH: tl.constexpr, DUMMY_ROW: tl.constexpr,
                         DUMMY_SLOT: tl.constexpr, BLOCK: tl.constexpr):
    req = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    first, end = tl.load(Cu + req), tl.load(Cu + req + 1)
    live = first + j < end
    at = req * WIDTH + j
    tl.store(Rows + at, tl.minimum(first + j, tl.maximum(first, end - 1)), j < WIDTH)
    tl.store(Write + at, tl.where(live, first + j, DUMMY_ROW), j < WIDTH)
    scratch_first = tl.load(ScratchCu + req)
    slot = tl.load(Scratch + scratch_first + j, (j < WIDTH) & live, other=DUMMY_SLOT)
    tl.store(Dst + at, slot, j < WIDTH)
    tl.store(Start + req, tl.load(Live + req))


@triton.jit(
    do_not_specialize=["scratch"],
    do_not_specialize_on_alignment=["Cu", "Tables", "Slots", "Firsts", "Req", "Positions", "Flat", "Cmp", "Ring"],
)
def history_layout_kernel(Cu, Tables, Slots, Firsts,
                          Req, Positions, Flat, Cmp, Ring,
                          TABLE_WIDTH: tl.constexpr, RATIO: tl.constexpr,
                          scratch, SHIFT: tl.constexpr, BLOCK: tl.constexpr):
    req = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    first, end = tl.load(Cu + req), tl.load(Cu + req + 1)
    row = first + j
    active = row < end
    kept = end - first
    position = tl.load(Firsts + req) + j
    table, slot = tl.load(Tables + req), tl.load(Slots + req)
    tl.store(Req + row, req, active)
    tl.store(Positions + row, position, active)
    tl.store(Flat + row, table * TABLE_WIDTH + position + SHIFT, active)
    cmp = tl.where(position % RATIO == RATIO - 1, -1, scratch + table)
    tl.store(Cmp + row, cmp, active)
    ring = slot * RATIO + position % RATIO
    tl.store(Ring + row, tl.where((j < kept) & (j >= kept - RATIO), ring, -1), active)


@triton.jit
def _draft_max(logits, peaks, ids, vocab, stride, BLOCK: tl.constexpr):
    part, row = tl.program_id(0), tl.program_id(1)
    index = part * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(logits + row.to(tl.int64) * stride + index, index < vocab, other=-float("inf")).to(tl.float32)
    peak = tl.max(values, axis=0)
    token = tl.min(tl.where(values == peak, index, 2147483647), axis=0)
    offset = row * tl.num_programs(0) + part
    tl.store(peaks + offset, peak)
    tl.store(ids + offset, token)


@triton.jit
def _draft_sums(logits, peaks, sums, vocab, stride, parts, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    part = tl.arange(0, WIDTH)
    peak = tl.max(tl.load(peaks + row * parts + part, part < parts, other=-float("inf")), axis=0)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = tl.zeros((BLOCK,), tl.float32)
    for i in range(0, vocab, 8192):
        x = tl.load(logits + row.to(tl.int64) * stride + i + col, i + col < vocab, other=-float("inf"))
        total += tl.exp(x.to(tl.float32) - peak)
    if logits.dtype.element_ty == tl.bfloat16:
        # Preserve the original sum order. Each thread loaded eight bf16 values,
        # while the final reduction reads fp32 in groups of four.
        col = col // 4096 * 4096 + (col % 8 // 4) * 2048 + col % 4096 // 8 * 4 + col % 4
    tl.store(sums + row * 8192 + col, total)


@triton.jit
def _draft_finish(peaks, ids, sums, tokens, round_tokens, confidence, parts, stride, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    part = tl.arange(0, WIDTH)
    offset = row * parts + part
    values = tl.load(peaks + offset, part < parts, other=-float("inf"))
    indices = tl.load(ids + offset, part < parts, other=2147483647)
    token = tl.min(tl.where(values == tl.max(values, axis=0), indices, 2147483647), axis=0)
    total = tl.sum(tl.load(sums + row * 8192 + tl.arange(0, 8192)), axis=0)
    tl.store(tokens + row, token)
    tl.store(round_tokens + row * stride, token)
    tl.store(confidence + row * stride, 1.0 / total)


def greedy_draft(logits, tokens, round_tokens, round_confidence):
    """Keep first-index ties and FP32 softmax order while splitting a long vocabulary across CTAs."""
    rows, vocab = logits.shape
    parts = triton.cdiv(vocab, 2048)
    width = triton.next_power_of_2(parts)
    peaks = logits.new_empty((rows, parts), dtype=torch.float32)
    ids = logits.new_empty((rows, parts), dtype=torch.int32)
    sums = logits.new_empty((rows, 8192), dtype=torch.float32)
    _draft_max[(parts, rows)](logits, peaks, ids, vocab, logits.stride(0), BLOCK=2048, num_warps=4)
    _draft_sums[(32, rows)](
        logits, peaks, sums, vocab, logits.stride(0), parts, WIDTH=width, BLOCK=256, num_warps=2,
    )
    _draft_finish[(rows,)](
        peaks, ids, sums, tokens, round_tokens, round_confidence, parts, round_tokens.stride(0),
        WIDTH=width, num_warps=16,
    )


@triton.jit(do_not_specialize=["table", "limit", "ignore_eos", "width"],
            do_not_specialize_on_alignment=["Start", "Cu"])
def stage_commit_rows(Start, Cu, Proposals, Metadata, DstStart, Count, DstCu, DstProposals,
                      table, limit, ignore_eos, width, STRIDE: tl.constexpr, BLOCK: tl.constexpr, Copies=()):
    req, j = tl.program_id(0), tl.arange(0, BLOCK)
    if table is not None:
        tl.store(Metadata, table)
        tl.store(Metadata + 1, limit)
        tl.store(Metadata + 2, ignore_eos)
    begin, end = tl.load(Cu + req), tl.load(Cu + req + 1)
    tl.store(DstStart + req, tl.load(Start + req))
    tl.store(Count + req, end - begin)
    if req == 0:
        tl.store(DstCu, 0)
    tl.store(DstCu + req + 1, end)
    proposal = tl.load(Proposals + req * width + j, j < width, other=0)
    tl.store(DstProposals + req * STRIDE + j, proposal, j < width)
    # Each state input has at most one entry per row of the captured proposal.
    idx = req * BLOCK + j
    for i in tl.static_range(len(Copies)):
        dst, src, count = Copies[i]
        tl.store(dst + idx, tl.load(src + idx, idx < count, other=0), idx < count)


@triton.jit(do_not_specialize_on_alignment=["Total"])
def commit_argmax_tiles(Logits, Total, Target, VOCAB: tl.constexpr, TILE: tl.constexpr):
    part, row = tl.program_id(0), tl.program_id(1)
    if row >= tl.load(Total):
        return
    cols = part * TILE + tl.arange(0, TILE)
    x = tl.load(Logits + row * VOCAB + cols, cols < VOCAB, other=float("-inf"))
    # Ordered keys tie both zeros and rank NaNs first, like torch.argmax.
    bits = x.to(tl.int32, bitcast=True)
    score = tl.where(x != x, 2147483647, tl.where(bits < 0, -2147483648 - bits, bits))
    best = tl.max(score, 0)
    token = tl.min(tl.where(score == best, cols, 2147483647), 0)
    parts = tl.num_programs(0)
    at = Target + row * 2 * parts + part
    tl.store(at, best)
    tl.store(at + parts, token)


@triton.jit
def greedy_commit_kernel(Target, Proposals, Counts, Cu, Firsts, Limits, IgnoreEos, Eos, Pool, Tables,
                         Packet, Retained, NextStarts, Terminal, PROPOSAL_STRIDE, PACKET_STRIDE,
                         POOL_WIDTH: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr,
                         PARTS: tl.constexpr = 0):
    """Request ``req``'s greedy commit, bit for bit what ``greedy_accept`` + the EOS lookup +
    ``retain_tokens`` + ``store_tokens_kernel`` compute: ``Target`` is each verify row's
    argmax or its tile winners. Writes the packet row (output tokens | accepted | count), ``Retained``,
    ``NextStarts``, ``Terminal`` and the retained tokens into the pool ``Pool`` points at."""
    req = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    col = j < WIDTH
    first, end = tl.load(Cu + req), tl.load(Cu + req + 1)
    count = tl.load(Counts + req)
    proposal = tl.load(Proposals + req * PROPOSAL_STRIDE + j, col, other=-1)
    valid = col & (first + j < end)
    if PARTS:
        part = tl.arange(0, triton.next_power_of_2(PARTS))
        at = Target + (first + j[:, None]) * (2 * PARTS) + part[None, :]
        active = valid[:, None] & (part[None, :] < PARTS)
        score = tl.load(at, active, other=-2147483648)
        tokens = tl.load(at + PARTS, active, other=-1)
        best = tl.max(score, 1)
        target = tl.min(tl.where(score == best[:, None], tokens, 2147483647), 1)
    else:
        target = tl.load(Target + first + j, valid, other=-1).to(tl.int32)
    live = (j < count - 1) & (j < WIDTH - 1)
    accepted = tl.minimum(tl.min(tl.where((proposal == target) & live | (j >= WIDTH - 1), BLOCK, j), 0), WIDTH - 1)
    token = tl.sum(tl.where(j == accepted, target, 0), 0)
    output = tl.where(j == accepted, token, proposal)
    output = tl.where((j > accepted) | (count == 0), -1, output)
    accepted = tl.maximum(tl.sum(((output >= 0) & col).to(tl.int32), 0) - 1, 0)
    eos = tl.load(Eos + tl.maximum(output, 0), col, other=0) != 0
    eos = eos & (output >= 0) & (tl.load(IgnoreEos + req) == 0)
    eos_end = tl.min(tl.where(eos, j + 1, WIDTH + 1), 0)
    start = tl.load(Firsts + req)
    remain = tl.maximum(tl.load(Limits + req) - start - 1, 0)
    retained = tl.minimum(tl.minimum(accepted + 1, remain), eos_end)
    retained = tl.where(count > 0, retained, 0).to(tl.int32)
    output = tl.where(j >= retained, -1, output)
    terminal = (count == 0) | (retained >= remain) | (retained >= eos_end)
    packet = Packet + req * PACKET_STRIDE
    tl.store(packet + j, output, col)
    tl.store(packet + WIDTH, accepted)
    tl.store(packet + WIDTH + 1, count)
    tl.store(Retained + req, retained)
    tl.store(NextStarts + req, start + retained)
    tl.store(Terminal + req, terminal.to(tl.int8))
    pool = tl.load(Pool).to(tl.pointer_type(tl.int32))
    table = tl.load(Tables + req).to(tl.int64)
    tl.store(pool + table * POOL_WIDTH + start + 1 + j, output, j < retained)


@triton.jit
def mtp_commit_streams_kernel(Features, Tail, Streams, TokenToReq, Cu, Slots, WIDTH: tl.constexpr,
                              BLOCK: tl.constexpr):
    """Verify row ``row``'s MTP input streams: its request's tail state for the request's
    first row, else the previous row's features."""
    row = tl.program_id(0)
    req = tl.load(TokenToReq + row)
    if row == tl.load(Cu + req):
        src = Tail + tl.load(Slots + req).to(tl.int64) * WIDTH
    else:
        src = Features + tl.maximum(row - 1, 0).to(tl.int64) * WIDTH
    dst = Streams + row.to(tl.int64) * WIDTH
    for start in range(0, WIDTH, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        tl.store(dst + offs, tl.load(src + offs, offs < WIDTH), offs < WIDTH)


@triton.jit
def mtp_commit_tail_kernel(Features, Tail, Cu, Slots, Retained, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    """Request ``req``'s tail state becomes the features of its last retained verify row; a
    request retaining nothing keeps its tail."""
    req = tl.program_id(0)
    retained = tl.load(Retained + req)
    if retained > 0:
        src = Features + (tl.load(Cu + req) + retained - 1).to(tl.int64) * WIDTH
        dst = Tail + tl.load(Slots + req).to(tl.int64) * WIDTH
        for start in range(0, WIDTH, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            tl.store(dst + offs, tl.load(src + offs, offs < WIDTH), offs < WIDTH)
