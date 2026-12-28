"""Host orchestration for the inline-dequant NVFP4 fused-MoE path.

Mirrors :mod:`bigrabbit.moe.fused` (gemm1 -> act -> gemm2 -> sum-reduce) but the two
grouped GEMMs read the NVFP4 expert cache directly and dequantize inside the K-loop,
so no BF16 copy of the experts is ever materialized.
"""

from __future__ import annotations

from functools import partial
from typing import Any, Dict

import torch
import triton
import triton.language as tl

from bigrabbit.kernel import moe_sum_reduce_triton
from bigrabbit.kernel.triton.e4m3_compat import e4m3_kernel_view
from bigrabbit.kernel.triton.nvfp4_fused_moe import (
    _decode_nvfp4_expert_once_kernel,
    _decode_nvfp4_marlin_kernel,
    _decode_nvfp4_moe_kernel,
    _e2m1_lut,
    _prefill_nvfp4_moe_kernel,
    _route_blocks_kernel,
)
from bigrabbit.layers import (
    gelu_and_mul,
    gelu_tanh_and_mul,
    silu_and_mul,
    swigluoai_and_mul,
)
from bigrabbit.moe.fused import moe_align_block_size
from bigrabbit.moe.nvfp4_backends import grouped_layout, grouped_limits

_ACT = {"gelu": gelu_and_mul, "gelu_tanh": gelu_tanh_and_mul}


def _run_act(
    activation: str,
    gate_up: torch.Tensor,
    out: torch.Tensor,
    act_alpha: float,
    act_limit: float | None,
) -> None:
    """gemm1 -> gemm2 activation dispatch. ``swigluoai`` (MiniMax-M3, clamped
    gpt-oss swiglu over the banks' uninterleaved [gate; up] halves) carries the
    per-model ``act_alpha``/``act_limit`` scalars (None: no clamp); ``silu`` clips
    with a non-None ``act_limit`` (GLM); the gelu kinds ignore both."""
    if activation == "swigluoai":
        limit = float("inf") if act_limit is None else act_limit
        swigluoai_and_mul(gate_up, out, alpha=act_alpha, limit=limit)
        return
    if activation == "silu":
        silu_and_mul(gate_up, out, limit=act_limit)
        return
    _ACT[activation](gate_up, out)

# Decode is captured into a CUDA graph, so the config must be fixed (no triton.autotune,
# which benchmarks at run time). Tuned offline against the NVFP4 decode kernels.
# These drive the original LUT-gather decode (_decode_gemm), kept only for A/B.
_DECODE_BLOCK_N = 64
_DECODE_BLOCK_KB = 128
_DECODE_WARPS = 4

# Marlin-style decode config (int32 wide loads + deferred reduction). Offline sweep over
# the qwen35/qwen3moe (I=512/768) decode shapes picked BLOCK_N=16, BLOCK_KW=16 (== 128
# k-values/iter), 4 warps -- the wide load lifts the gate/up GEMM ~43%->~51% of peak BW.
_DECODE_MARLIN_BLOCK_N = 16
_DECODE_MARLIN_BLOCK_KW = 16
_DECODE_MARLIN_WARPS = 4


def _tl_dtype(dt: torch.dtype):
    if dt == torch.bfloat16:
        return tl.bfloat16
    if dt == torch.float16:
        return tl.float16
    return tl.float32


def _decode_gemm(
    a: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    glob: torch.Tensor,
    c: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    mul_routed_weight: bool,
    a_row_is_route: bool,
) -> None:
    M, top_k = topk_ids.shape
    N = packed.shape[1]
    K = packed.shape[2] * 2
    scale = e4m3_kernel_view(scale)
    total_routes = M * top_k
    grid = (total_routes, triton.cdiv(N, _DECODE_BLOCK_N))
    _decode_nvfp4_moe_kernel[grid](
        a, packed, scale, glob, c, topk_weights, topk_ids,
        _e2m1_lut(a.device.index),
        total_routes, N, K,
        a.stride(0), a.stride(1),
        packed.stride(0), packed.stride(1), packed.stride(2),
        scale.stride(0), scale.stride(1), scale.stride(2),
        glob.stride(0), glob.stride(1),
        c.stride(0), c.stride(1), c.stride(2),
        topk_weights.stride(0), topk_weights.stride(1),
        topk_ids.stride(0), topk_ids.stride(1),
        BLOCK_SIZE_N=_DECODE_BLOCK_N,
        BLOCK_SIZE_KB=_DECODE_BLOCK_KB,
        TOP_K=top_k,
        A_ROW_IS_ROUTE=a_row_is_route,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        compute_type=_tl_dtype(c.dtype),
        num_warps=_DECODE_WARPS,
    )


def _decode_gemm_marlin(
    a: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    glob: torch.Tensor,
    c: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    mul_routed_weight: bool,
    a_row_is_route: bool,
) -> None:
    """Marlin-style decode GEMV: int32 wide loads + deferred reduction
    (:func:`_decode_nvfp4_marlin_kernel`). ``packed`` is the uint8 ``[S, N, K//2]`` bank;
    it is reinterpreted as int32 ``[S, N, K//8]`` (contiguous, K%8==0 for NVFP4)."""
    M, top_k = topk_ids.shape
    N = packed.shape[1]
    K = packed.shape[2] * 2
    packed_i32 = packed.view(torch.int32)  # [S, N, K // 8]
    scale = e4m3_kernel_view(scale)
    total_routes = M * top_k
    grid = (total_routes, triton.cdiv(N, _DECODE_MARLIN_BLOCK_N))
    _decode_nvfp4_marlin_kernel[grid](
        a, packed_i32, scale, glob, c, topk_weights, topk_ids,
        _e2m1_lut(a.device.index),
        total_routes, N, K,
        a.stride(0), a.stride(1),
        packed_i32.stride(0), packed_i32.stride(1), packed_i32.stride(2),
        scale.stride(0), scale.stride(1), scale.stride(2),
        glob.stride(0), glob.stride(1),
        c.stride(0), c.stride(1), c.stride(2),
        topk_weights.stride(0), topk_weights.stride(1),
        topk_ids.stride(0), topk_ids.stride(1),
        BLOCK_SIZE_N=_DECODE_MARLIN_BLOCK_N,
        BLOCK_SIZE_KW=_DECODE_MARLIN_BLOCK_KW,
        TOP_K=top_k,
        A_ROW_IS_ROUTE=a_row_is_route,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        compute_type=_tl_dtype(c.dtype),
        num_warps=_DECODE_MARLIN_WARPS,
    )


# Routes per Triton expert-once block; a slot with more routes spans consecutive blocks, adjacent in
# the grid so the repeat reads of its tile hit L2. 2 measured fastest at every AR and SD shape
# (48 registers); 4 and 8 cost 3-10% on the AR shapes and 8 also on the SD shapes.
_BLOCK_ROWS = 2


def _route_blocks(topk_ids: torch.Tensor, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Group a layer call's routes by cache slot for the expert-once GEMV: ``block_slot[b]``
    (-1: no expert) and ``block_rows[b, :]`` (route index ``token * top_k + k``, or -1), at
    most ``M * top_k`` blocks. One tiny launch shared by the gate/up and the down GEMV."""
    flat = topk_ids.reshape(-1)
    block_slot = torch.empty_like(flat)
    block_rows = torch.empty((flat.numel(), width), dtype=flat.dtype, device=flat.device)
    if width == 8 and 512 < flat.numel() <= 2048:
        from bigrabbit.kernel.nvfp4_grouped import module

        module().route(flat, block_slot, block_rows)
        return block_slot, block_rows
    _route_blocks_kernel[(1,)](
        flat, block_slot, block_rows, flat.numel(),
        R=width, BLOCK_T=triton.next_power_of_2(flat.numel()), num_warps=4,
    )
    return block_slot, block_rows


# Expert-once decode config: the marlin per-thread tile (2 words x 1 column of a 16-word
# chunk), so one row's arithmetic and reduction order are the marlin kernel's, at twice the
# warps and columns: the per-row [16, 8] activation loads then stay below the thread count
# and take the weight tile's layout without a conversion. 64 columns (2 per thread) needs
# 115 registers and is not faster.
_DECODE_ONCE_BLOCK_N = 32
_DECODE_ONCE_BLOCK_KW = 16
_DECODE_ONCE_WARPS = 8


def _decode_gemm_expert_once(
    a: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    glob: torch.Tensor,
    c: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    mul_routed_weight: bool,
    a_row_is_route: bool,
    blocks: tuple[torch.Tensor, torch.Tensor | None],
    mma_blocks: int,
) -> None:
    """Expert-once decode GEMV (:func:`_decode_nvfp4_expert_once_kernel`) over the route
    grouping ``blocks`` of :func:`_route_blocks`; same bank layout as the marlin GEMV."""
    block_slot, block_rows = blocks
    if mma_blocks:
        from bigrabbit.kernel.nvfp4_grouped import module

        module().run(
            a, packed, scale.view(torch.uint8), glob, topk_weights, block_slot, block_rows,
            c, a_row_is_route, mul_routed_weight, mma_blocks,
        )
        return

    top_k = topk_ids.shape[1]
    N = packed.shape[1]
    K = packed.shape[2] * 2
    packed_i32 = packed.view(torch.int32)  # [S, N, K // 8]
    scale = e4m3_kernel_view(scale)
    grid = (block_slot.numel(), triton.cdiv(N, _DECODE_ONCE_BLOCK_N))
    _decode_nvfp4_expert_once_kernel[grid](
        a, packed_i32, scale, glob, c, topk_weights, block_slot, block_rows,
        _e2m1_lut(a.device.index),
        N, K,
        a.stride(0), a.stride(1),
        packed_i32.stride(0), packed_i32.stride(1), packed_i32.stride(2),
        scale.stride(0), scale.stride(1), scale.stride(2),
        glob.stride(0), glob.stride(1),
        c.stride(0), c.stride(1), c.stride(2),
        topk_weights.stride(0), topk_weights.stride(1),
        BLOCK_SIZE_N=_DECODE_ONCE_BLOCK_N,
        BLOCK_SIZE_KW=_DECODE_ONCE_BLOCK_KW,
        R=_BLOCK_ROWS,
        TOP_K=top_k,
        A_ROW_IS_ROUTE=a_row_is_route,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        compute_type=_tl_dtype(c.dtype),
        num_warps=_DECODE_ONCE_WARPS,
    )


def _fused_experts_decode_nvfp4(
    gemm_fn,
    hidden_states: torch.Tensor,
    gate_up_packed: torch.Tensor,
    gate_up_scale: torch.Tensor,
    gate_up_global: torch.Tensor,
    down_packed: torch.Tensor,
    down_scale: torch.Tensor,
    down_global: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str,
    apply_router_weight_on_input: bool,
    act_alpha: float = 1.702,
    act_limit: float | None = None,
    *,
    silu_out: torch.Tensor | None = None,
    late=None,
) -> torch.Tensor:
    """Shared decode body (gemm1 -> act -> gemm2 -> sum-reduce); ``gemm_fn`` is the
    expert-once GEMV (:func:`_decode_gemm_expert_once`), the marlin-style per-route int32
    GEMV (:func:`_decode_gemm_marlin`) or the original LUT-gather GEMV (:func:`_decode_gemm`),
    all with the same calling convention."""
    M, H = hidden_states.shape
    top_k = topk_ids.shape[1]
    two_i = gate_up_packed.shape[1]
    inter = two_i // 2
    dev, dt = hidden_states.device, hidden_states.dtype

    ic1 = silu_out if silu_out is not None else torch.empty((M, top_k, two_i), device=dev, dtype=dt)
    ic2 = silu_out if silu_out is not None else torch.empty((M * top_k, inter), device=dev, dtype=dt)
    ic3 = torch.empty((M, top_k, H), device=dev, dtype=dt)
    for phase in range(2 if late else 1):
        if phase:
            stream, gemm_fn = late
            torch.cuda.current_stream(dev).wait_stream(stream)
        gemm_fn(
            hidden_states, gate_up_packed, gate_up_scale, gate_up_global,
            ic1, topk_weights, topk_ids, apply_router_weight_on_input, False,
        )
        if silu_out is None:
            _run_act(activation, ic1.view(-1, two_i), ic2, act_alpha, act_limit)
        gemm_fn(
            ic2, down_packed, down_scale, down_global,
            ic3, topk_weights, topk_ids, not apply_router_weight_on_input, True,
        )
    out = torch.empty_like(hidden_states)
    moe_sum_reduce_triton(ic3, out)
    return out


def fused_experts_decode_nvfp4_marlin(
    hidden_states: torch.Tensor,
    gate_up_packed: torch.Tensor,
    gate_up_scale: torch.Tensor,
    gate_up_global: torch.Tensor,
    down_packed: torch.Tensor,
    down_scale: torch.Tensor,
    down_global: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str = "silu",
    apply_router_weight_on_input: bool = False,
    act_alpha: float = 1.702,
    act_limit: float | None = None,
) -> torch.Tensor:
    """Decode inline-NVFP4 MoE using the Marlin-style int32 wide-load GEMV, one program per
    route. Retained as the A/B baseline of the expert-once path."""
    return _fused_experts_decode_nvfp4(
        _decode_gemm_marlin,
        hidden_states, gate_up_packed, gate_up_scale, gate_up_global,
        down_packed, down_scale, down_global,
        topk_weights, topk_ids, activation, apply_router_weight_on_input,
        act_alpha, act_limit,
    )


def _grouped_blocks(hidden_states, down_packed, gate_up_global, down_global, routes: int) -> int:
    if hidden_states.is_contiguous() and grouped_layout(
            hidden_states.dtype, down_packed, gate_up_global, down_global):
        return min(grouped_limits(hidden_states.device)[0], routes)
    return 0


def fused_experts_decode_nvfp4_expert_once(
    hidden_states: torch.Tensor,
    gate_up_packed: torch.Tensor,
    gate_up_scale: torch.Tensor,
    gate_up_global: torch.Tensor,
    down_packed: torch.Tensor,
    down_scale: torch.Tensor,
    down_global: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str = "silu",
    apply_router_weight_on_input: bool = False,
    act_alpha: float = 1.702,
    act_limit: float | None = None,
    *,
    fill=None,
    grouped: bool = True,
) -> torch.Tensor:
    """Share weight tiles across routes. SM89 and SM120 use BF16 MMA with FP32 accumulation,
    which sums in a different order from the Triton GEMV."""
    mma_blocks = _grouped_blocks(
        hidden_states, down_packed, gate_up_global, down_global, topk_ids.numel()
    ) if grouped else 0
    silu_out = None
    if mma_blocks:
        topk_ids = topk_ids.int()
        topk_weights = topk_weights.float().contiguous()
        if activation == "silu" and act_limit is None:
            silu_out = hidden_states.new_empty((topk_ids.numel(), gate_up_packed.shape[1] // 2))
    project = partial(_decode_gemm_expert_once, mma_blocks=mma_blocks)
    late = None
    if fill and silu_out is not None:
        from bigrabbit.kernel.nvfp4_grouped import module

        stream, missing, count, owners, first_id, experts = fill
        n = topk_ids.numel()
        # Each distinct expert including the padding group wastes at most seven rows.
        capacity = min(n, (n + 7 * (experts + 1)) // 8)
        slots = topk_ids.new_empty((2, capacity))
        rows = topk_ids.new_empty((2, capacity, 8))
        module().partition(topk_ids.contiguous(), missing, count, owners, first_id, experts, slots, rows)
        blocks = slots[0], rows[0]
        # Misses are sparse. The projection strides over all groups even on a cold cache.
        late_blocks = 8 if mma_blocks > 32 else mma_blocks
        late = stream, partial(project, blocks=(slots[1], rows[1]), mma_blocks=late_blocks)
    elif (silu_out is not None and not apply_router_weight_on_input and topk_ids.shape[1] == 8
          and len(hidden_states) <= 4 and hidden_states.shape[1] == 2048
          and gate_up_packed.shape[1:] == (1024, 1024) and down_packed.shape[1:] == (2048, 256)
          and hidden_states.data_ptr() % 32 == 0 and silu_out.data_ptr() % 32 == 0):
        blocks = topk_ids.contiguous().view(-1), None
    else:
        if fill:
            torch.cuda.current_stream(hidden_states.device).wait_stream(fill[0])
        blocks = _route_blocks(topk_ids, 8 if mma_blocks else _BLOCK_ROWS)
    gemm = partial(project, blocks=blocks)
    return _fused_experts_decode_nvfp4(
        gemm,
        hidden_states, gate_up_packed, gate_up_scale, gate_up_global,
        down_packed, down_scale, down_global,
        topk_weights, topk_ids, activation, apply_router_weight_on_input,
        act_alpha, act_limit, silu_out=silu_out, late=late,
    )


def fused_experts_decode_nvfp4_serial(
    hidden_states: torch.Tensor,
    gate_up_packed: torch.Tensor,
    gate_up_scale: torch.Tensor,
    gate_up_global: torch.Tensor,
    down_packed: torch.Tensor,
    down_scale: torch.Tensor,
    down_global: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str = "silu",
    apply_router_weight_on_input: bool = False,
    act_alpha: float = 1.702,
    act_limit: float | None = None,
) -> torch.Tensor:
    """Original LUT-gather decode (one program per route, full K reduction). Retained for
    A/B benchmarking against the marlin decode path; not on the production decode path."""
    return _fused_experts_decode_nvfp4(
        _decode_gemm,
        hidden_states, gate_up_packed, gate_up_scale, gate_up_global,
        down_packed, down_scale, down_global,
        topk_weights, topk_ids, activation, apply_router_weight_on_input,
        act_alpha, act_limit,
    )


def _prefill_config(M: int) -> Dict[str, int]:
    # ``BLOCK_SIZE_M`` is coupled to host-side ``moe_align_block_size`` (token padding),
    # so it cannot be picked by triton.autotune; chosen by offline sweeps over
    # (BLOCK_M, BLOCK_N, BLOCK_KB, num_warps, num_stages): MiniMax-M2 shapes up to
    # M=1024, Flash-Next shapes (E=512, H=2560, I=640, top-10) at M=2048..8192.
    if M <= 64:
        return dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=64, BLOCK_SIZE_KB=32,
                    GROUP_SIZE_M=1, num_warps=8, num_stages=4)
    if M <= 1024:
        return dict(BLOCK_SIZE_M=32, BLOCK_SIZE_N=64, BLOCK_SIZE_KB=32,
                    GROUP_SIZE_M=8, num_warps=8, num_stages=4)
    # Three stages keep the next activation, packed weights and scales in flight.
    return dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=128, BLOCK_SIZE_KB=32,
                GROUP_SIZE_M=8, num_warps=4, num_stages=3)


def _prefill_gemm(
    a: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    glob: torch.Tensor,
    c: torch.Tensor,
    topk_weights_flat: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_valid_tokens: int,
    kernel_top_k: int,
    mul_routed_weight: bool,
    cfg: Dict[str, Any],
) -> None:
    N = packed.shape[1]
    K = packed.shape[2] * 2
    EM = sorted_ids.shape[0]
    scale = e4m3_kernel_view(scale)
    grid = lambda META: (  # noqa: E731
        triton.cdiv(EM, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
    )
    _prefill_nvfp4_moe_kernel[grid](
        a, packed, scale, glob, c, topk_weights_flat, sorted_ids, expert_ids,
        num_tokens_post_padded,
        N, K, EM, num_valid_tokens,
        a.stride(0), a.stride(1),
        packed.stride(0), packed.stride(1), packed.stride(2),
        scale.stride(0), scale.stride(1), scale.stride(2),
        glob.stride(0), glob.stride(1),
        c.stride(1), c.stride(2),
        topk_weights_flat.stride(0),
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=kernel_top_k,
        compute_type=_tl_dtype(c.dtype),
        FUSE=c.shape[-1] * 2 == N,
        **cfg,
    )


def fused_experts_nvfp4(
    hidden_states: torch.Tensor,
    gate_up_packed: torch.Tensor,
    gate_up_scale: torch.Tensor,
    gate_up_global: torch.Tensor,
    down_packed: torch.Tensor,
    down_scale: torch.Tensor,
    down_global: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
    activation: str = "silu",
    apply_router_weight_on_input: bool = False,
    act_alpha: float = 1.702,
    act_limit: float | None = None,
    expert_map: torch.Tensor | None = None,
    *,
    grouped: bool = True,
) -> torch.Tensor:
    """Prefill with physical bank rows, or logical IDs and their expert_map.
    A shared prefill pool can hold this layer in any slots. Padding keeps ID -1.
    """
    M, H = hidden_states.shape
    top_k = topk_ids.shape[1]
    two_i = gate_up_packed.shape[1]
    inter = two_i // 2
    dev, dt = hidden_states.device, hidden_states.dtype
    # Sparse prompts waste most of a 32-row prefill tile on padding.
    num_valid = topk_ids.numel()
    if grouped and num_valid <= min(2048, 8 * num_experts) and _grouped_blocks(
            hidden_states, down_packed, gate_up_global, down_global, num_valid):
        slots = topk_ids if expert_map is None else expert_map[topk_ids].masked_fill_(topk_ids < 0, -1)
        return fused_experts_decode_nvfp4_expert_once(
            hidden_states, gate_up_packed, gate_up_scale, gate_up_global,
            down_packed, down_scale, down_global, topk_weights, slots,
            activation, apply_router_weight_on_input, act_alpha, act_limit,
        )
    cfg = _prefill_config(M)

    # Both aligners must give a masked position a written, zero-weight output.
    sorted_ids, expert_ids, ntpp = moe_align_block_size(
        topk_ids.clamp_min(0), cfg["BLOCK_SIZE_M"], num_experts, expert_map
    )
    tw = topk_weights.masked_fill(topk_ids < 0, 0).reshape(-1)

    fuse = (M > 1024 and activation == "silu" and act_limit is None and dt == torch.bfloat16
            and two_i % cfg["BLOCK_SIZE_N"] == 0 and torch.version.cuda is not None)
    ic2 = torch.empty((M * top_k, inter), device=dev, dtype=dt)
    ic1 = ic2.view(M, top_k, inter) if fuse else torch.empty((M, top_k, two_i), device=dev, dtype=dt)
    _prefill_gemm(
        hidden_states, gate_up_packed, gate_up_scale, gate_up_global, ic1,
        tw, sorted_ids, expert_ids, ntpp, num_valid, top_k,
        apply_router_weight_on_input, cfg,
    )
    if not fuse:
        _run_act(activation, ic1.view(-1, two_i), ic2, act_alpha, act_limit)
    ic3 = torch.empty((M, top_k, H), device=dev, dtype=dt)
    _prefill_gemm(
        ic2, down_packed, down_scale, down_global, ic3,
        tw, sorted_ids, expert_ids, ntpp, num_valid, 1,
        not apply_router_weight_on_input, cfg,
    )
    out = torch.empty_like(hidden_states)
    moe_sum_reduce_triton(ic3, out)
    return out


__all__ = [
    "fused_experts_decode_nvfp4_expert_once",
    "fused_experts_decode_nvfp4_marlin",
    "fused_experts_decode_nvfp4_serial",
    "fused_experts_nvfp4",
]
