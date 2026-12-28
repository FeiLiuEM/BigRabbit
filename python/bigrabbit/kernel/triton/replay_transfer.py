"""Transfer convolution history and retained per-layer records without gather temporaries."""

import math

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["row", "slot", "width"])
def stage_round(Starts, Previous, Packed, row, slot, width):
    start = tl.load(Starts).to(tl.int32)
    # The complete span must fit while the previous start is still a valid rollback point.
    if Previous is not None:
        width += start - tl.load(Previous)
    tl.store(Packed, row)
    tl.store(Packed + 1, slot)
    tl.store(Packed + 2, width)
    tl.store(Packed + 3, start)


@triton.jit(do_not_specialize_on_alignment=["Rows", "Slots", "Starts", "Retained"])
def _window(Conv, Window, Rows, Slots, Starts, Retained,
            LAYERS: tl.constexpr, DIM: tl.constexpr, TAPS: tl.constexpr,
            WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    layer, request = tl.program_id(1), tl.program_id(2)
    row = tl.load(Rows + request).to(tl.int64)
    if row < 0:
        return
    slot = tl.load(Slots + request).to(tl.int64)
    end = tl.load(Starts + request)
    if Retained is not None:
        kept = tl.load(Retained + request)
        if kept <= 0:
            return
        end += kept
    channel = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # Both stores keep the layers of a slot adjacent, with opposite tap/channel order.
    state = Conv + ((slot * LAYERS + layer) * DIM + channel) * TAPS
    ring = Window + (row * LAYERS + layer) * WIDTH * DIM + channel
    for tap in tl.static_range(TAPS):
        p = ring + ((end + WIDTH - TAPS + tap) % WIDTH) * DIM
        if Retained is None:
            tl.store(p, tl.load(state + tap, channel < DIM), channel < DIM)
        else:
            tl.store(state + tap, tl.load(p, channel < DIM), channel < DIM)


def transfer_window(conv, window, rows, slots, starts, retained=None):
    layers, _, dim, taps = conv.shape
    _window[(triton.cdiv(dim, 256), layers, rows.numel())](
        conv, window, rows, slots, starts, retained, layers, dim, taps, window.shape[2], 256)


@triton.jit(do_not_specialize_on_alignment=["Rows", "Slots", "Starts", "Retained"])
def _restore(State, Records, Rows, Slots, Starts, Retained, state_layer, state_slot,
             record_layer, record_row, WIDTH: tl.constexpr, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    layer, request = tl.program_id(1), tl.program_id(2)
    kept = tl.load(Retained + request)
    if kept <= 0:
        return
    row = tl.load(Rows + request).to(tl.int64)
    slot = tl.load(Slots + request).to(tl.int64)
    column = (tl.load(Starts + request) + kept - 1) % WIDTH
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    src = Records + row * record_row + layer * record_layer + column * SIZE
    dst = State + slot * state_slot + layer * state_layer
    tl.store(dst + i, tl.load(src + i, i < SIZE), i < SIZE)


def restore_record(state, records, rows, slots, starts, retained):
    size = math.prod(state.shape[2:])
    block = min(512, triton.next_power_of_2(size))
    _restore[(triton.cdiv(size, block), state.shape[0], rows.numel())](
        state, records, rows, slots, starts, retained, *state.stride()[:2], *records.stride()[:2],
        records.shape[2] - 1, size, block, num_warps=1 if block <= 32 else 4)
