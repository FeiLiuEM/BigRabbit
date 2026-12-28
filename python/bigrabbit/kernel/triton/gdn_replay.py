# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ReplaySSM a84849410ab56cc2b23432969eb2ecfc42a13d9c:
#   vllm/model_executor/layers/fla/ops/fused_recurrent_replayssm.py
#   vllm/model_executor/layers/fla/ops/gdn_replayssm_spec_decode.py
"""GatedDeltaNet ReplaySSM kernels: recurrent state = checkpoint + update records.

Per value head the recurrent state is a ``[V, K]`` matrix ``S`` (``y = S @ q``). A request
keeps the checkpoint ``S_b`` covering its inputs before position ``b`` and, for every later
consumed position ``p``, the record ``(u_p, k_p, g_p)``: the delta-rule update vector, the
l2-normalized key and the log-decay. Records live in a per-request ring of ``R`` entries
addressed by absolute position, ``p & (R - 1)``, so rolling the valid range forward never
moves data. The state after the records ``[b, b + n)`` is

    S = exp(sum g) * S_b + sum_i exp(sum of the g after i) * u_i k_i^T.

``b`` lives on the GPU (``start[row]``); every fold decision reads it there. A sequence
whose next ``width`` inputs would not fit the ring (``p + width - b > R``) folds all its
records into the checkpoint, and ``b`` then becomes ``p``. Folds run as their own launch
before any kernel appends records: an appended record reuses the ring entry of the oldest
one, which every layer and head must have read first.

Precision: products and accumulations run in fp32; reconstruction uses 3xTF32 dots.
The u, k and g records are stored in fp32, so records do not introduce an extra
activation-dtype rounding between calls. Checkpoints retain their configured dtype.
Reconstruction and recurrent evaluation use different accumulation orders and need
not agree bit for bit.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from bigrabbit.kernel.gdn_precision import RECURRENCE_TL_DTYPE


@triton.jit
def _replayed_state(state, u, k, g, slot, row, start, count, i_hv, i_h, o_v, o_k,
                    mask_v, mask_k, stride_state, stride_u, stride_k, stride_g,
                    HV: tl.constexpr, H: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
                    R: tl.constexpr, BC: tl.constexpr, COMPUTE_DTYPE: tl.constexpr):
    """One ``[BV, BK]`` tile of the state after the records ``[start, start + count)``."""
    tl.static_assert(u.dtype.element_ty == COMPUTE_DTYPE and k.dtype.element_ty == COMPUTE_DTYPE
                     and g.dtype.element_ty == COMPUTE_DTYPE,
                     "ReplaySSM records must use the recurrence compute dtype")
    p_s = state + slot.to(tl.int64) * stride_state + i_hv * V * K
    S = tl.load(p_s + o_v[:, None] * K + o_k[None, :],
                mask=mask_v[:, None] & mask_k[None, :], other=0.0).to(COMPUTE_DTYPE)
    o_c = tl.arange(0, BC)
    valid = o_c < count
    ring = (start + o_c) & (R - 1)
    row = row.to(tl.int64)
    p_g = g + row * stride_g + i_hv * R
    total = tl.sum(tl.load(p_g + ring, mask=valid, other=0.0), axis=0, dtype=COMPUTE_DTYPE)
    # Decay after each record, summed back from the last one: the terms that matter have
    # small exponents and keep their own precision (total - prefix would cancel).
    g_next = tl.load(p_g + ((ring + 1) & (R - 1)), mask=o_c + 1 < count, other=0.0)
    coef = tl.where(valid, tl.exp(tl.cumsum(g_next, axis=0, reverse=True)), 0.0)
    b_u = tl.load(u + row * stride_u + (i_hv * R + ring[None, :]) * V + o_v[:, None],
                  mask=mask_v[:, None] & valid[None, :], other=0.0).to(COMPUTE_DTYPE)
    b_k = tl.load(k + row * stride_k + (i_h * R + ring[:, None]) * K + o_k[None, :],
                  mask=valid[:, None] & mask_k[None, :], other=0.0).to(COMPUTE_DTYPE)
    return S * tl.exp(total) + tl.dot(b_u * coef[None, :], b_k, out_dtype=COMPUTE_DTYPE,
                                    input_precision="tf32x3")


@triton.jit
def _four_taps(x0, x1, x2, x3, w0, w1, w2, w3):
    # The rolling convolution rounds each product before its pairwise sum.
    even = libdevice.mul_rn(x0, w0) + libdevice.mul_rn(x2, w2)
    odd = libdevice.mul_rn(x1, w1) + libdevice.mul_rn(x3.to(tl.float32), w3)
    value = even + odd
    return value / (1.0 + tl.exp(-value))


@triton.jit
def _conv_head(x, weight, ring, t, pos, col, stride_x, W: tl.constexpr, D: tl.constexpr):
    current = tl.load(x + t * stride_x + col)
    # The earlier three entries wrap at most once and cannot overlap this window.
    cursor = pos % W
    tl.store(ring + cursor * D + col, current)
    prev = ()
    for j in tl.static_range(3):
        step = 3 - j
        older = tl.where(cursor < step, cursor + W, cursor) - step
        src = tl.where(t < step, ring, x)
        offset = tl.where(t < step, older * D, (t - step) * stride_x)
        prev += (tl.load(src + offset + col).to(tl.float32),)
    weight4 = tl.load(weight + col[:, None] * 4 + tl.arange(0, 4)[None, :])
    even, odd = tl.split(tl.reshape(weight4.to(tl.float32), (col.shape[0], 2, 2)))
    w0, w2 = tl.split(even)
    w1, w3 = tl.split(odd)
    result = _four_taps(prev[0], prev[1], prev[2], current, w0, w1, w2, w3)
    return result.to(x.dtype.element_ty)


@triton.jit
def _prepare_gate(a, b, A_log, dt_bias, dec, g, row, t, hv, dst, stride_a, stride_b, stride_g,
                  HV: tl.constexpr, R: tl.constexpr, valid=None):
    neg = -tl.exp(tl.load(A_log + hv, valid).to(tl.float32))
    z = tl.load(a + t * stride_a + hv, valid).to(tl.float32) + tl.load(dt_bias + hv, valid).to(tl.float32)
    log_decay = neg * tl.where(z <= 20., tl.log(1. + tl.exp(z)), z)
    beta = 1. / (1. + tl.exp(-tl.load(b + t * stride_b + hv, valid).to(tl.float32)))
    tl.store(g + row * stride_g + hv * R + dst, log_decay, valid)
    tl.store(dec + t * 2 * HV + hv, tl.exp(log_decay), valid)
    tl.store(dec + t * 2 * HV + hv + HV, beta, valid)


@triton.jit
def _prepare_window(x, a, b, A_log, dt_bias, query, dec, scale, k, g, cu_seqlens, rows, positions, pad,
                    weight, window, values, stride_window, W: tl.constexpr,
                    stride_x, stride_a, stride_b, stride_k, stride_g, nt,
                    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, R: tl.constexpr):
    h, n, tid = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = tl.load(rows + n).to(tl.int64)
    bos = tl.load(cu_seqlens + n).to(tl.int64)
    eos = tl.load(cu_seqlens + n + 1).to(tl.int64)
    idx = tl.arange(0, K)
    # Only Q programs own the output padding.
    if pad is not None:
        if (row < 0) | (tid >= eos):
            if h >= H:
                return
            for j in tl.static_range(HV // H):
                tl.store(pad + (tid * HV + h * (HV // H) + j) * K + idx, 0.)
            return
    elif row < 0:
        return
    if weight is not None:
        D: tl.constexpr = (2 * H + HV) * K
        pos = tl.load(positions) + tid
        dst = pos & (R - 1)
        # One parallel gate block replaces duplicate special functions in every V warp.
        if h == 2 * H + HV:
            hv = tl.arange(0, triton.next_power_of_2(HV))
            _prepare_gate(a, b, A_log, dt_bias, dec, g, row, tid, hv, dst, stride_a, stride_b, stride_g,
                          HV, R, hv < HV)
            return
        xh = _conv_head(x, weight, window + row * stride_window, tid, pos, h * K + idx, stride_x, W, D)
        if h < 2 * H:
            # Each Q or K reduction uses a full block, as in the unfused path.
            y = xh.to(tl.float32)
            y = y / tl.sqrt(tl.sum(y * y, 0) + 1e-6)
            if h < H:
                tl.store(query + (tid * H + h) * K + idx, y * scale)
            else:
                tl.store(k + row * stride_k + ((h - H) * R + dst) * K + idx, y)
        else:
            hv = h - 2 * H
            tl.store(values + (tid * HV + hv) * K + idx, xh)
        return
    for t in range(bos + tid, eos, nt):
        pos = tl.load(positions + bos) + (t - bos).to(tl.int32)
        dst = pos & (R - 1)
        src = x + t * stride_x + h * K
        q = tl.load(src + idx).to(tl.float32)
        key = tl.load(src + H * K + idx).to(tl.float32)
        q = q / tl.sqrt(tl.sum(q * q, 0) + 1e-6) * scale
        key = key / tl.sqrt(tl.sum(key * key, 0) + 1e-6)
        tl.store(query + (t * H + h) * K + idx, q)
        tl.store(k + row * stride_k + (h * R + dst) * K + idx, key)
        for j in tl.static_range(HV // H):
            hv = h * (HV // H) + j
            _prepare_gate(a, b, A_log, dt_bias, dec, g, row, t, hv, dst, stride_a, stride_b, stride_g,
                          HV, R)


@triton.jit
def _prepare_replay(x, a, b, A_log, dt_bias, qk, dec, scale, stride_x, stride_a, stride_b,
                    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, BK: tl.constexpr,
                    QK: tl.constexpr, AB: tl.constexpr):
    h, t = tl.program_id(0), tl.program_id(1)
    if QK:
        idx = tl.arange(0, BK)
        src = x + t * stride_x + h * K
        dst = qk + (t * 2 * H + h) * K
        q = tl.load(src + idx, idx < K, 0.).to(tl.float32)
        k = tl.load(src + H * K + idx, idx < K, 0.).to(tl.float32)
        q = q / tl.sqrt(tl.sum(q * q, 0) + 1e-6) * scale
        k = k / tl.sqrt(tl.sum(k * k, 0) + 1e-6)
        tl.store(dst + idx, q, idx < K)
        tl.store(dst + H * K + idx, k, idx < K)
    if AB:
        for j in tl.static_range(HV // H):
            hv = h * (HV // H) + j
            neg = -tl.exp(tl.load(A_log + hv).to(tl.float32))
            z = tl.load(a + t * stride_a + hv).to(tl.float32) + tl.load(dt_bias + hv).to(tl.float32)
            g = neg * tl.where(z <= 20., tl.log(1. + tl.exp(z)), z)
            beta = 1. / (1. + tl.exp(-tl.load(b + t * stride_b + hv).to(tl.float32)))
            dst = dec + t * 3 * HV + hv
            tl.store(dst, g)
            tl.store(dst + HV, tl.exp(g))
            tl.store(dst + 2 * HV, beta)


from triton.experimental import gluon
import triton.experimental.gluon.language as gl
from triton.experimental.gluon.language.nvidia.ampere import mma_v2


@gluon.jit
def _add(x, y):
    return x + y


@gluon.jit
def _tf32(x):
    return gl.inline_asm_elementwise("cvt.rna.tf32.f32 $0, $1;", constraints="=r,r",
                                     args=[x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _split_pairs(X, M: gl.constexpr):
    X = gl.reshape(X, (M, 4, 4, 4, 2))
    X = gl.permute(X, (0, 3, 2, 1, 4))
    a, b = gl.split(gl.reshape(X, (M, 16, 4, 2)))
    aa, ab = gl.split(gl.reshape(a, (M, 16, 2, 2)))
    ba, bb = gl.split(gl.reshape(b, (M, 16, 2, 2)))
    a0, a2 = gl.split(aa)
    b0, b2 = gl.split(ba)
    a1, a3 = gl.split(ab)
    b1, b3 = gl.split(bb)
    parts = (a0, b0, a1, b1, a2, b2, a3, b3)
    result = ()
    for j in gl.static_range(8):
        result += (gl.convert_layout(parts[j], gl.BlockedLayout([1, 1], [2, 16], [4, 1], [1, 0])),)
    return result


@gluon.jit
def _inner(S, vec):
    p = gl.fma(S[0], vec[0], S[1] * vec[1])
    for j in gl.static_range(2, 8):
        p = gl.fma(S[j], vec[j], p)
    return gl.sum(p, 1)


@gluon.jit
def _history(rec_u, rec_k, i_v, b0, count, reverse_coef, K: gl.constexpr, V: gl.constexpr, R: gl.constexpr,
             BV: gl.constexpr, NW: gl.constexpr, L: gl.constexpr, N: gl.constexpr):
    C: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [NW, 1], [1, 0])
    M: gl.constexpr = gl.NVMMADistributedLayout([2, 0], [1, NW], [16, 8])
    A: gl.constexpr = gl.DotOperandLayout(0, M, 1)
    sk = gl.arange(0, K, layout=gl.SliceLayout(0, C))
    ov = i_v * BV + gl.arange(0, BV, layout=gl.SliceLayout(1, A))
    uc = gl.arange(0, N, layout=gl.SliceLayout(0, A))
    kc = gl.arange(0, N, layout=gl.SliceLayout(1, C))
    ur = (b0 + uc) & (R - 1)
    kr = (b0 + kc) & (R - 1)
    lhs = gl.load(rec_u + ur[None, :] * V + ov[:, None], uc[None, :] < count, 0.)
    bk = gl.load(rec_k + kr[:, None] * K + sk[None, :], kc[:, None] < count, 0.)
    weights = gl.gather(reverse_coef, R - 1 - uc, 0)[None, :]
    history = gl.allocate_shared_memory(gl.float32, [N, K], gl.SwizzledSharedLayout(4, 1, 8, [1, 0]), bk)
    rhs = history.load(gl.DotOperandLayout(1, M, 1))
    hi_u, hi_k = _tf32(lhs * weights), _tf32(rhs)
    # Triton's TF32x3 residual contracts the unrounded product with -hi_u.
    lo_u = gl.fma(lhs, weights, -hi_u)
    acc = gl.full((BV, K), 0., gl.float32, layout=M)
    acc = mma_v2(lo_u, hi_k, acc, input_precision="tf32")
    acc = mma_v2(hi_u, rhs - hi_k, acc, input_precision="tf32")
    acc = gl.where(acc == acc, acc, 0.)
    acc = mma_v2(hi_u, hi_k, acc, input_precision="tf32")
    scratch = gl.allocate_shared_memory(gl.float32, [BV, K], gl.SwizzledSharedLayout(2, 1, 8, [1, 0]), acc)
    return scratch.load(L)


@gluon.jit
def _warp_replay(qk, dec, values, out, state, u, k, g, start, cu_seqlens, slots, rows, positions,
                 stride_v, stride_state, stride_u, stride_k, stride_g, HV: gl.constexpr,
                 H: gl.constexpr, K: gl.constexpr, V: gl.constexpr, R: gl.constexpr,
                 BV: gl.constexpr, NW: gl.constexpr, SOLO8: gl.constexpr):
    i_v, i_hv, i_n = gl.program_id(0), gl.program_id(1), gl.program_id(2)
    row = gl.load(rows + i_n)
    if row < 0:
        return
    bos = 0 if SOLO8 else gl.load(cu_seqlens + i_n).to(gl.int64)
    eos = gl.load(cu_seqlens + i_n + 1).to(gl.int64)
    pos = gl.load(positions + bos)
    b0 = gl.load(start + row)
    slot = gl.load(slots + i_n)
    i_h = i_hv // (HV // H)
    row = row.to(gl.int64)
    rec_u = u + row * stride_u + i_hv * R * V
    rec_k = k + row * stride_k + i_h * R * K
    rec_g = g + row * stride_g + i_hv * R
    D: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
    # A row belongs to sixteen lanes. Keep the original four pairs and the
    # butterfly order of the Tensor Core output, including its warp sums.
    L: gl.constexpr = gl.DistributedLinearLayout(
        [[0, 1], [0, 32], [0, 64], [8, 0]],
        [[0, 8], [0, 16], [0, 2], [0, 4], [1, 0]], [[2, 0], [4, 0]], [], [BV, K])
    sv = i_v * BV + gl.arange(0, BV, layout=gl.SliceLayout(1, L))
    col = gl.arange(0, K, layout=gl.SliceLayout(0, L))
    p_s = state + slot.to(gl.int64) * stride_state + i_hv * V * K
    S = gl.load(p_s + sv[:, None] * K + col[None, :]).to(gl.float32)
    count = pos - b0
    if count > 0:
        oc = gl.arange(0, R, layout=D)
        ring = (b0 + oc) & (R - 1)
        log_decay = gl.load(rec_g + ring, oc < count, 0.)
        total = gl.sum(log_decay, 0)
        # Keep the suffix sums reversed. The MMA fragment can gather them in
        # that order, avoiding both lane reversals and the second load of g.
        rev = R - 1 - oc
        g_next = gl.where(oc == 0, 0., gl.gather(log_decay, (rev + 1) & (R - 1), 0))
        reverse_coef = gl.where(rev < count, gl.exp(gl.associative_scan(g_next, 0, _add)), 0.)
        factor = gl.exp(total)
        scaled = gl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", constraints="=f,f,f",
                                           args=[S, factor], dtype=gl.float32, is_pure=True, pack=1)
        if count <= 16:
            delta0 = _history(rec_u, rec_k, i_v, b0, count, reverse_coef, K, V, R, BV, NW, L, 16)
        else:
            delta0 = _history(rec_u, rec_k, i_v, b0, count, reverse_coef, K, V, R, BV, NW, L, 32)
        s = scaled + delta0
    else:
        s = S
    P: gl.constexpr = gl.BlockedLayout([1, 1], [2, 16], [4, 1], [1, 0])
    v = i_v * BV + gl.arange(0, BV, layout=gl.SliceLayout(1, P))
    states = _split_pairs(s, BV)
    # Like Basalt's rec_block, load a short group before advancing the state in order.
    PREFETCH: gl.constexpr = 4 if SOLO8 else 2
    for first in range(0, eos - bos, PREFETCH):
        window = ()
        for i in gl.static_range(PREFETCH):
            t = first + i
            tok = bos + t
            live = tok < eos
            dst = (pos + t) & (R - 1)
            query = gl.load(qk + (tok * H + i_h) * K + col, live, 0.)
            key = gl.load(rec_k + dst * K + col, live, 0.)
            val = gl.load(values + tok * stride_v + i_hv * V + v, live, 0.).to(gl.float32)
            pre = dec + tok * 2 * HV + i_hv
            beta = gl.load(pre + HV, live, 0.)
            decay = gl.load(pre, live, 0.)
            window += ((tok, dst, query, key, val, beta, decay),)
        for i in gl.static_range(PREFETCH):
            tok, dst, query, key, val, beta, decay = window[i]
            keys = _split_pairs(key, 1)
            queries = _split_pairs(query, 1)
            prev = ()
            for j in gl.static_range(8):
                prev += (states[j] * decay,)
            delta = beta * (val - _inner(prev, keys))
            states = ()
            for j in gl.static_range(8):
                states += (gl.fma(delta[:, None], keys[j], prev[j]),)
            gl.store(out + (tok * HV + i_hv) * V + v, _inner(states, queries), tok < eos)
            gl.store(rec_u + dst * V + v, delta, tok < eos)


@triton.jit
def _replay_kernel(qk, dec, qkv, out, state, u, k, g, start, cu_seqlens, slots,
                   rows, positions, stride_qkv, stride_state,
                   stride_u, stride_k, stride_g, HV: tl.constexpr, H: tl.constexpr,
                   K: tl.constexpr, V: tl.constexpr, R: tl.constexpr, BK: tl.constexpr,
                   BV: tl.constexpr, BC: tl.constexpr, COMPUTE_DTYPE: tl.constexpr):
    i_v, i_n, i_hv = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = tl.load(rows + i_n)
    if row < 0:  # padding: the output was allocated zeroed, records stay untouched
        return
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    pos = tl.load(positions + bos)
    b0 = tl.load(start + row)
    slot = tl.load(slots + i_n)
    i_h = i_hv // (HV // H)
    o_v = i_v * BV + tl.arange(0, BV)
    o_k = tl.arange(0, BK)
    mask_v, mask_k = o_v < V, o_k < K
    S = _replayed_state(state, u, k, g, slot, row, b0, pos - b0, i_hv, i_h, o_v, o_k,
                        mask_v, mask_k, stride_state, stride_u, stride_k, stride_g,
                        HV, H, K, V, R, BC, COMPUTE_DTYPE)

    # One program per key head writes its shared key record.
    owns_k = (i_v == 0) & (i_hv % (HV // H) == 0)
    row = row.to(tl.int64)
    rec_u = u + row * stride_u + i_hv * R * V
    rec_k = k + row * stride_k + i_h * R * K
    rec_g = g + row * stride_g + i_hv * R
    for t in range(0, eos - bos):
        tok = bos + t
        p = qkv + tok * stride_qkv
        prep = qk + (tok * 2 * H + i_h) * K
        b_q = tl.load(prep + o_k, mask_k, 0.)
        b_k = tl.load(prep + H * K + o_k, mask_k, 0.)
        b_v = tl.load(p + 2 * H * K + i_hv * V + o_v, mask=mask_v, other=0.0).to(COMPUTE_DTYPE)
        pre = dec + tok * 3 * HV + i_hv
        b_g = tl.load(pre)
        b_beta = tl.load(pre + 2 * HV)
        S = S * tl.load(pre + HV)
        b_u = b_beta * (b_v - tl.sum(S * b_k[None, :], axis=1, dtype=COMPUTE_DTYPE))
        S = S + b_u[:, None] * b_k[None, :]
        tl.store(out + (tok * HV + i_hv) * V + o_v,
                 tl.sum(S * b_q[None, :], axis=1, dtype=COMPUTE_DTYPE).to(out.dtype.element_ty),
                 mask=mask_v)
        tl.static_assert(b_u.dtype == u.dtype.element_ty and b_k.dtype == k.dtype.element_ty
                         and b_g.dtype == g.dtype.element_ty,
                         "ReplaySSM computed updates must match the record dtype")
        ring = (pos + t) & (R - 1)
        tl.store(rec_u + ring * V + o_v, b_u, mask=mask_v)
        if owns_k:
            tl.store(rec_k + ring * K + o_k, b_k, mask=mask_k)
        if i_v == 0:
            tl.store(rec_g + ring, b_g)


@triton.jit
def _fold_kernel(state, u, k, g, start, rows, srcs, dsts, ends, widths, num_layers,
                 stride_state_layer, stride_state, stride_u_layer, stride_u, stride_k_layer,
                 stride_k, stride_g_layer, stride_g, HV: tl.constexpr, H: tl.constexpr,
                 K: tl.constexpr, V: tl.constexpr, R: tl.constexpr, BK: tl.constexpr,
                 BV: tl.constexpr, BC: tl.constexpr, WIDTH: tl.constexpr,
                 COMPUTE_DTYPE: tl.constexpr):
    i_v, i_x, i_hv = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    entry, layer = i_x // num_layers, (i_x % num_layers).to(tl.int64)
    row = tl.load(rows + entry)
    if row < 0:
        return
    if WIDTH < 0:
        width = tl.load(widths + entry)
    else:
        width = WIDTH
    end = tl.load(ends + entry)
    b0 = tl.load(start + row)
    if (width > 0) & (end + width - b0 <= R):
        return  # the next ``width`` inputs still fit: nothing to fold
    src = tl.load(srcs + entry)
    dst = tl.load(dsts + entry)
    state = state + layer * stride_state_layer
    i_h = i_hv // (HV // H)
    o_v = i_v * BV + tl.arange(0, BV)
    o_k = tl.arange(0, BK)
    mask_v, mask_k = o_v < V, o_k < K
    S = _replayed_state(state, u + layer * stride_u_layer, k + layer * stride_k_layer,
                        g + layer * stride_g_layer, src, row, b0, end - b0, i_hv, i_h, o_v, o_k,
                        mask_v, mask_k, stride_state, stride_u, stride_k, stride_g,
                        HV, H, K, V, R, BC, COMPUTE_DTYPE)
    p_s = state + dst.to(tl.int64) * stride_state + i_hv * V * K
    tl.store(p_s + o_v[:, None] * K + o_k[None, :], S.to(state.dtype.element_ty),
             mask=mask_v[:, None] & mask_k[None, :])


@triton.jit(do_not_specialize=["n"])  # one compile for every batch size
def _advance_kernel(start, stats, rows, ends, widths, n, R: tl.constexpr, WIDTH: tl.constexpr,
                    BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK)
    row = tl.load(rows + o, mask=o < n, other=-1)
    live = row >= 0
    end = tl.load(ends + o, mask=live, other=0)
    if WIDTH < 0:
        width = tl.load(widths + o, mask=live, other=0)
    else:
        width = WIDTH
    b0 = tl.load(start + row, mask=live, other=0)
    fold = live & (end + width - b0 > R)
    tl.store(start + row, end, mask=fold)
    tl.store(stats, tl.load(stats) + tl.sum(fold.to(tl.int64), axis=0))
    tl.store(stats + 1, tl.load(stats + 1) + tl.sum(tl.where(fold, end - b0, 0).to(tl.int64), axis=0))


@triton.jit
def _conv4_kernel(x, weight, window, out, cu_seqlens, rows, positions, stride_x, stride_window,
                  D, W, physical, BD: tl.constexpr):
    i_n, i_d = tl.program_id(0), tl.program_id(1)
    row = tl.load(rows + i_n)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1)
    o_d = i_d * BD + tl.arange(0, BD)
    mask_d = o_d < D
    if physical is not None:
        for t in range(tl.where(row < 0, 0, eos), physical):
            tl.store(out + t * D + o_d, 0., mask_d)
    if row < 0:
        return
    count = eos - bos
    pos = tl.load(positions + bos)
    ring = window + row.to(tl.int64) * stride_window
    # Keep the preceding three inputs in registers for the next speculative token.
    taps = ()
    for j in tl.static_range(4):
        w = tl.load(weight + o_d * 4 + j, mask_d, 0.0).to(tl.float32)
        taps += (w,)
    prev = ()
    for j in tl.static_range(3):
        addr = ring + ((pos + W - 3 + j) % W) * D + o_d
        prev += (tl.load(addr, mask_d, 0.0).to(tl.float32),)
    for t in range(count):
        cur = tl.load(x + (bos + t) * stride_x + o_d, mask_d, 0.0)
        value = _four_taps(prev[0], prev[1], prev[2], cur, taps[0], taps[1], taps[2], taps[3])
        tl.store(out + (bos + t) * D + o_d, value, mask_d)
        tl.store(ring + ((pos + t) % W) * D + o_d, cur, mask_d)
        prev = (prev[1], prev[2], cur.to(tl.float32))


@triton.jit
def _conv_kernel(x, weight, window, out, cu_seqlens, rows, positions, stride_x, stride_window,
                 D, W, stride_t, KW: tl.constexpr, BKW: tl.constexpr, BD: tl.constexpr):
    i_n, i_d, i_t = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = tl.load(rows + i_n)
    if row < 0:
        return
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    count = tl.load(cu_seqlens + i_n + 1) - tl.load(cu_seqlens + i_n)
    pos = tl.load(positions + bos)
    o_d = i_d * BD + tl.arange(0, BD)
    mask_d = o_d < D
    o_j = tl.arange(0, BKW)
    tap = o_j < KW
    w = tl.load(weight + o_d[:, None] * KW + o_j[None, :],
                mask=mask_d[:, None] & tap[None, :], other=0.0).to(tl.float32)
    ring = window + row.to(tl.int64) * stride_window
    # Positions are independent (one reads ring slots of inputs before ``pos`` and writes its
    # own; W >= KW - 1 + T keeps those apart), so the programs of a sequence interleave them.
    for t in range(i_t, count, stride_t):
        # Inputs before ``pos`` come from the ring; this call's own inputs from ``x``.
        p = pos + t - (KW - 1) + o_j
        own = p >= pos
        x_own = tl.load(x + (bos + p - pos)[None, :] * stride_x + o_d[:, None],
                        mask=mask_d[:, None] & (tap & own)[None, :], other=0.0)
        x_old = tl.load(ring + ((p + W) % W)[None, :] * D + o_d[:, None],
                        mask=mask_d[:, None] & (tap & ~own)[None, :], other=0.0)
        acc = tl.sum((x_own.to(tl.float32) + x_old.to(tl.float32)) * w, axis=1)
        tl.store(out + (bos + t) * D + o_d, (acc / (1.0 + tl.exp(-acc))).to(out.dtype.element_ty),
                 mask=mask_d)
        tl.store(ring + ((pos + t) % W) * D + o_d,
                 tl.load(x + (bos + t) * stride_x + o_d, mask=mask_d), mask=mask_d)


_BV = 32


def gdn_replay(
    qkv: torch.Tensor,        # [tokens, 2*H*K + HV*V] post-conv q|k|v, activation dtype
    a: torch.Tensor,          # [tokens, HV] raw decay input
    b: torch.Tensor,          # [tokens, HV] raw beta input
    A_log: torch.Tensor,      # [HV] fp32
    dt_bias: torch.Tensor,    # [HV] fp32
    state: torch.Tensor,      # [slots, HV, V, K] checkpoints
    u: torch.Tensor,          # [rows, HV, R, V] update-vector records
    k: torch.Tensor,          # [rows, H, R, K] normalized-key records
    g: torch.Tensor,          # [rows, HV, R] fp32 log-decay records
    start: torch.Tensor,      # [rows] int32 checkpoint position b per record row
    cu_seqlens: torch.Tensor,  # [n+1] int32 input offsets per sequence
    slots: torch.Tensor,      # [n] int32 checkpoint slot per sequence
    rows: torch.Tensor,       # [n] int32 record row per sequence; < 0 = padding
    positions: torch.Tensor,  # [tokens] int32 absolute position of each input
    scale: float,
    *, conv: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Gated delta rule over each sequence's inputs ``[p, p + T)`` (``p`` = position of its
    first input), starting from its checkpoint plus the records ``[b, p)``. Returns
    ``[tokens, HV, V]`` and writes the records of ``[p, p + T)``; needs ``p + T - b <= R``.
    Padding rows get zero output and write nothing. With conv=(weight, window)
    the inputs are raw and the convolution window receives them before replay."""
    HV, R, V = u.shape[1:]
    H, K = k.shape[1], k.shape[3]
    warp = torch.version.cuda is not None and K == 128 and V % 32 == 0 and R == 32
    solo = warp and slots.shape[0] == 1 and V == K
    if conv is not None and not (solo and conv[0].shape[1] == 4):
        qkv = gdn_replay_conv(qkv, *conv, cu_seqlens, rows, positions)
        conv = None
    if warp:
        out = (qkv.new_empty if solo else qkv.new_zeros)((qkv.shape[0], HV, V))
        qk = qkv.new_empty((qkv.shape[0], H*K), dtype=torch.float32)
        dec = qkv.new_empty((qkv.shape[0], 2*HV), dtype=torch.float32)
        nt = triton.cdiv(qkv.shape[0], slots.shape[0])
        weight, window = conv or (None, None)
        values = qkv.new_empty((qkv.shape[0], HV * V)) if conv else qkv[:, 2 * H * K:]
        _prepare_window[(2 * H + HV + 1 if conv else H, slots.shape[0], nt)](
            qkv, a, b, A_log, dt_bias, qk, dec, scale, k, g, cu_seqlens, rows, positions,
            out if solo else None, weight, window, values if conv else None,
            window.stride(0) if conv else 0, window.shape[1] if conv else 0,
            qkv.stride(0), a.stride(0), b.stride(0), k.stride(0), g.stride(0), nt,
            H, HV, K, R, num_warps=4,
        )
        _warp_replay[(V // 16, HV, slots.shape[0])](
            qk, dec, values, out, state, u, k, g, start, cu_seqlens, slots, rows, positions,
            values.stride(0), state.stride(0), u.stride(0), k.stride(0), g.stride(0),
            HV, H, K, V, R, 16, 4, solo and nt == 8, num_warps=4, num_stages=2,
        )
        return out
    out = qkv.new_zeros(qkv.shape[0], HV, V)
    grid = (triton.cdiv(V, _BV), slots.shape[0], HV)
    qk = qkv.new_empty((qkv.shape[0], 2*H*K), dtype=torch.float32)
    dec = qkv.new_empty((qkv.shape[0], 3*HV), dtype=torch.float32)
    _prepare_replay[(H, qkv.shape[0])](
        qkv, a, b, A_log, dt_bias, qk, dec, scale, qkv.stride(0), a.stride(0), b.stride(0),
        H, HV, K, triton.next_power_of_2(K), True, True, num_warps=4,
    )
    _replay_kernel[grid](
        qk, dec,
        qkv, out, state, u, k, g, start, cu_seqlens, slots, rows,
        positions, qkv.stride(0), state.stride(0), u.stride(0),
        k.stride(0), g.stride(0), HV=HV, H=H, K=K, V=V, R=R, BK=triton.next_power_of_2(K),
        BV=_BV, BC=max(16, R), COMPUTE_DTYPE=RECURRENCE_TL_DTYPE, num_warps=4, num_stages=2,
    )
    return out


def gdn_replay_advance(
    start: torch.Tensor,   # [rows] int32
    stats: torch.Tensor,   # [2] int64 (folds, folded records), accumulated
    rows: torch.Tensor,    # [n] int32; < 0 = padding
    ends: torch.Tensor,    # [n] int32 position the fold would reach
    widths: torch.Tensor | int,  # [n] int32 inputs to make room for, or one width for all
    ring: int,             # R
) -> None:
    """Move ``b`` to ``end`` wherever ``end + width - b > R`` -- the test gdn_replay_fold
    applies -- after that fold, before any kernel reads ``b`` again."""
    n = rows.shape[0]
    fixed = widths if isinstance(widths, int) else -1
    # All real rows fit the record table. A user-specified graph may include more padding rows.
    block = triton.next_power_of_2(max(start.numel(), n, 16))
    _advance_kernel[(1,)](start, stats, rows, ends, widths if fixed < 0 else rows, n, R=ring,
                          WIDTH=fixed, BLOCK=block)


def gdn_replay_fold(
    state: torch.Tensor,  # [layers, slots, HV, V, K]
    u: torch.Tensor,      # [layers, rows, HV, R, V]
    k: torch.Tensor,      # [layers, rows, H, R, K]
    g: torch.Tensor,      # [layers, rows, HV, R]
    start: torch.Tensor,  # [rows] int32
    rows: torch.Tensor,   # [n] int32 record row; < 0 = padding
    src: torch.Tensor,    # [n] int32 source checkpoint slot
    dst: torch.Tensor,    # [n] int32 destination slot
    ends: torch.Tensor,   # [n] int32 position the state is taken at
    widths: torch.Tensor | int,  # [n] int32, or one width for all
) -> None:
    """For every layer, write into ``dst`` the state after the records ``[b, end)``
    following the checkpoint in ``src``. ``width == 0`` always does it (export);
    ``width > 0`` only when ``end + width - b > R`` (fold). Records and ``b`` are unchanged."""
    num_layers, _, HV, R, V = u.shape
    H, K = k.shape[2], k.shape[4]
    fixed = widths if isinstance(widths, int) else -1
    grid = (triton.cdiv(V, _BV), rows.shape[0] * num_layers, HV)
    _fold_kernel[grid](
        state, u, k, g, start, rows, src, dst, ends, widths if fixed < 0 else rows, num_layers,
        state.stride(0), state.stride(1), u.stride(0), u.stride(1), k.stride(0), k.stride(1),
        g.stride(0), g.stride(1), HV=HV, H=H, K=K, V=V, R=R, BK=triton.next_power_of_2(K),
        BV=_BV, BC=max(16, R), WIDTH=fixed, COMPUTE_DTYPE=RECURRENCE_TL_DTYPE, num_warps=4,
    )


def gdn_replay_conv(
    x: torch.Tensor,           # [tokens, D] raw conv inputs
    weight: torch.Tensor,      # [D, KW] depthwise conv weight
    window: torch.Tensor,      # [rows, W, D] raw conv inputs by absolute position, p % W
    cu_seqlens: torch.Tensor,  # [n+1] int32
    rows: torch.Tensor,        # [n] int32; < 0 = padding
    positions: torch.Tensor,   # [tokens] int32
) -> torch.Tensor:
    """Causal depthwise conv + silu for inputs at positions ``[p, p + T)`` whose earlier
    ``KW - 1`` inputs are read from the window, which then receives this call's inputs.
    Needs ``W >= KW - 1 + T``. The target conv state is never touched."""
    D, KW = weight.shape
    sequences = cu_seqlens.shape[0] - 1
    if KW == 4 and torch.version.cuda is not None:
        out = (x.new_empty if sequences == 1 else x.new_zeros)((x.shape[0], D))
        _conv4_kernel[(sequences, triton.cdiv(D, 128))](
            x, weight, window, out, cu_seqlens, rows, positions, x.stride(0), window.stride(0),
            D, window.shape[1], x.shape[0] if sequences == 1 else None, BD=128, num_warps=2,
        )
        return out
    out = x.new_zeros(x.shape[0], D)
    BD = 256
    stride_t = triton.cdiv(x.shape[0], sequences)  # programs per sequence; longer ones loop
    _conv_kernel[(sequences, triton.cdiv(D, BD), stride_t)](
        x, weight, window, out, cu_seqlens, rows, positions, x.stride(0), window.stride(0), D,
        window.shape[1], stride_t, KW=KW, BKW=triton.next_power_of_2(KW), BD=BD, num_warps=4,
    )
    return out


__all__ = ["gdn_replay", "gdn_replay_advance", "gdn_replay_conv", "gdn_replay_fold"]
