// Prompt and verification GQA, 8 heads x 256 channels per KV head.
// Tiling inspired by Basalt qsa_dec_attn_body_verify.inc and qsa_prompt_attn_body_warp.inc (MIT, Copyright (c) 2026 Jesús Gulfo).
#pragma once

#include <bigrabbit/utils.cuh>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <type_traits>
#include <tvm/ffi/container/tensor.h>

namespace qsa_verify {
using u32 = uint32_t;
using bf = __nv_bfloat16;

struct Bank {
    const uint4 *k, *v;
    const uint16_t *ks, *vs;
    int pitch;
};

__device__ __forceinline__ u32 scaled_pair(u32 pair, u32 scale) {
    // The sign selects a bias of 128 or 256 for the remaining seven bits.
    u32 y;
    asm("{ .reg .b32 q; fma.rn.bf16x2 q,%1,%2,%3; fma.rn.bf16x2 %0,q,%4,%5; }"
        : "=r"(y) : "r"((pair & 0x00800080) | 0x43004300), "r"(0xbf80bf80u),
          "r"((pair & 0x007f007f) | 0x43004300), "r"(scale), "r"(0x80008000u));
    return y;
}

// A resolved entry is either a physical resident row or an offset into the gathered rows.
__device__ __forceinline__ int64_t cell(int slot, int pitch, int head) {
    return int64_t(slot < 0 ? -2 - slot : slot) * pitch + head;
}

struct Row {
    const uint4 *key;
    const uint2 *value;
    u32 ks, vs;
};

__device__ __forceinline__ Row resolve(Bank cache, Bank scratch, int slot, int head) {
    if (slot == -1) return {cache.k, nullptr, 0, 0};
    const auto bank = slot < 0 ? cache : scratch;
    const auto p = cell(slot, bank.pitch, head);
    return {bank.k + p * 16, reinterpret_cast<const uint2 *>(bank.v) + p * 32, bank.ks[p], bank.vs[p]};
}

__device__ __forceinline__ void stage_key(const Row *rows, uint4 (*keys)[16]) {
    const int lane = threadIdx.x % 32, r = lane / 2;
    const auto key = rows[r].key;
    const int size = rows[r].value ? 16 : 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int chunk = 2 * i + lane % 2;
        const u32 dst = __cvta_generic_to_shared(keys[r] + (chunk ^ (r & 7)));
        asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;" ::
                     "r"(dst), "l"(key + chunk), "r"(size) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

struct Fragment { u32 v[4]; };

__device__ __forceinline__ Fragment matrix(const uint4 *src) {
    Fragment f;
    const u32 ptr = __cvta_generic_to_shared(src);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(f.v[0]), "=r"(f.v[1]), "=r"(f.v[2]), "=r"(f.v[3]) : "r"(ptr) : "memory");
    return f;
}

__device__ __forceinline__ void mma(float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void dot(float (&score)[4], const uint2 (&query)[16], const uint4 (*keys)[16],
                                    const u32 (&ks)[2]) {
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
        const auto code = matrix(keys[lane % 16] + ((i + lane / 16) ^ (lane & 7)));
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            u32 a[4];
#pragma unroll
            for (int k = 0; k < 4; ++k)
                a[k] = scaled_pair(__byte_perm(code.v[k], 0, j ? 0x4342 : 0x4140), ks[k % 2]);
            mma(score, a, j ? query[i].y : query[i].x, j ? query[i + 1].y : query[i + 1].x);
        }
    }
}

__device__ __forceinline__ float exp2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ u32 transpose_pair(float a, float b) {
    u32 v;
    asm("{ .reg .b32 x; cvt.rn.bf16x2.f32 x,%2,%1; movmatrix.sync.aligned.m8n8.trans.b16 %0,x; }"
        : "=r"(v) : "f"(a), "f"(b));
    return v;
}

__device__ __forceinline__ void maxima(float (&score)[4], const bool (&valid)[2], float (&top)[2]) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
        score[i] = valid[i / 2] ? score[i] * (1.4426950408889634f / 16) : -1.e20f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float m = fmaxf(score[h], score[h + 2]);
#pragma unroll
        for (int s = 4; s <= 16; s *= 2) m = fmaxf(m, __shfl_xor_sync(~0u, m, s));
        top[h] = m;
    }
}

__device__ __forceinline__ void softmax(float (&score)[4], const bool (&valid)[2], const float (&top)[2],
                                        float (&peak)[2], float (&norm)[2], float (&alpha)[2], u32 (&b)[2]) {
    const int l = threadIdx.x % 4;
    float p[4];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float m = fmaxf(top[h], peak[h]);
        alpha[h] = exp2_approx(peak[h] - m);
        peak[h] = m;
#pragma unroll
        for (int i = h; i < 4; i += 2) {
            float v = valid[i / 2] ? exp2_approx(score[i] - m) : 0.0f;
            p[i] = v;
            // Match the 16-column reduction over adjacent entries, then XOR 4, 2 and 8.
            v += __shfl_xor_sync(~0u, v, 4);
            v += __shfl_xor_sync(~0u, v, 16);
            v += __shfl_xor_sync(~0u, v, 8);
            score[i] = v;
        }
        norm[h] = fmaf(norm[h], alpha[h], score[h] + score[h + 2]);
    }
    // V's K dimension has only 16 tokens, so the same four-value layout fits one MMA.
    const u32 lo = transpose_pair(p[0], p[1]), hi = transpose_pair(p[2], p[3]);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int src = 2 * (l % 2) + j;
        const auto a = __shfl_sync(~0u, lo, src, 4);
        const auto c = __shfl_sync(~0u, hi, src, 4);
        b[j] = l < 2 ? a : c;
    }
}

struct Pages {
    const int *table, *owners;
    int pitch, width, requests, count;

    __device__ void select(int row) {
        const int req = owners[row];
        if (unsigned(req) < requests) table += int64_t(req) * pitch;
        else width = 0;
    }

    __device__ int physical(const int *indices, int col) const {
        const int idx = col < 2051 ? indices[col] : -1;
        const int page = (unsigned(idx) >> 6) < width ? table[idx >> 6] : -1;
        return unsigned(page) < count ? page * 64 + (idx & 63) : -1;
    }
};

template <typename Source, typename Output>
__global__ __launch_bounds__(128, 2) void verify(const bf *q, int stride, Bank cache, Source source,
                                                 const int *indices, Output *partial, float *lse) {
    constexpr bool paged = std::is_same_v<Source, Pages>;
    const int split = blockIdx.x, head = blockIdx.y, row = blockIdx.z;
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int g = lane / 4, l = lane % 4;
    __shared__ int high[4];
    // A split holds at most 17 tiles, padded to four. Paged rows stream 16 at a time.
    __shared__ Row slots[(paged ? 16 : 20) * 16];
    __shared__ int tokens[paged ? 9 * 256 : 1];
    indices += row * 2051;
    int limit = 0;
    if constexpr (paged) {
        source.select(row);
#pragma unroll 2
        for (int i = t; i < 9 * 256; i += 128) {
            const int token = source.physical(indices, i);
            tokens[i] = -2 - token;
            if (token >= 0) limit = i / 16 + 1;
        }
    } else {
        const int shift = __ffs(gridDim.x) - 1;
        const int start = (split * 129 >> shift) * 16;
        const int end = min(2051, ((split + 1) * 129 >> shift) * 16);
#pragma unroll
        for (int part = 0; part < 3; ++part) {
            const int i = t + part * 128;
            const int idx = start + i < end ? indices[start + i] : -1;
            if (i < 20 * 16) slots[i] = resolve(cache, source, idx, head);
            if (idx != -1) limit = i / 16 + 1;
        }
    }
    limit = __reduce_max_sync(~0u, limit);
    if (lane == 0) high[warp] = limit;
    __syncthreads();
    const int tiles = max(max(high[0], high[1]), max(high[2], high[3]));
    const auto *x = reinterpret_cast<const uint2 *>(q + row * stride + (head * 8 + g) * 256);
    uint2 query[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) query[i] = x[4 * i + l];

    // Each warp scores a different tile. Consume all four in the original softmax order.
    __shared__ uint4 keys[4][16][16];
    __shared__ float2 maxima_by_tile[4][4];
    __shared__ float4 sums[4][4];
    __shared__ uint2 weights[4][32];
    float acc[4][4] = {};
    float peak[2] = {-1.e20f, -1.e20f}, norm[2] = {};
    if (!paged && tiles) stage_key(slots + warp * 16, keys[warp]);
    for (int it = 0; it < tiles; it += 4) {
        const int local = paged ? it % 16 : it;
        if (paged && !local) {
            if (it) __syncthreads();
#pragma unroll
            for (int i = t; i < 256; i += 128)
                slots[i] = resolve(cache, cache, tokens[it * 16 + i], head);
            __syncthreads();
            stage_key(slots + warp * 16, keys[warp]);
        }
        const Row *pos = slots + local * 16;
        uint2 v[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const auto ptr = pos[j * 16 + l * 4 + r].value;
                v[j][r] = ptr ? ptr[warp * 8 + g] : uint2{};
            }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        const u32 ks[] = {pos[16 * warp + g].ks * 65537u, pos[16 * warp + g + 8].ks * 65537u};
        float score[4] = {};
        dot(score, query, keys[warp], ks);
        // K is warp-local, so the next four tiles can arrive during the softmax and V updates.
        if (it + 4 < tiles && (!paged || local < 12)) {
            __syncwarp();
            stage_key(pos + 64 + warp * 16, keys[warp]);
        }
        const bool valid[] = {bool(pos[16 * warp + g].value), bool(pos[16 * warp + g + 8].value)};
        float top[2];
        maxima(score, valid, top);
        if (g == 0) maxima_by_tile[warp][l] = make_float2(top[0], top[1]);
        __syncthreads();
        // Tile maxima are independent, but the BF16 probabilities need the running maximum.
        float prior[2] = {peak[0], peak[1]};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 qmax = maxima_by_tile[j][l];
            peak[0] = fmaxf(peak[0], qmax.x);
            peak[1] = fmaxf(peak[1], qmax.y);
            if (j < warp) {
                prior[0] = peak[0];
                prior[1] = peak[1];
            }
        }
        float scale[2], total[2] = {};
        u32 bits[2];
        softmax(score, valid, top, prior, total, scale, bits);
        weights[warp][lane] = make_uint2(bits[0], bits[1]);
        if (g == 0) sums[warp][l] = make_float4(scale[0], scale[1], total[0], total[1]);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 d = sums[j][l];
            const float alpha[] = {d.x, d.y};
            norm[0] = fmaf(norm[0], d.x, d.z);
            norm[1] = fmaf(norm[1], d.y, d.w);
            const uint2 b = weights[j][lane];
            const Row *group = pos + j * 16 + l * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                u32 a[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc[i][k] *= alpha[k & 1];
                    const auto lo = v[j][k & 2], hi = v[j][(k & 2) + 1];
                    const u32 x = k & 1 ? lo.y : lo.x;
                    const u32 y = k & 1 ? hi.y : hi.x;
                    a[k] = scaled_pair(__byte_perm(x, y, 0x0400 + i * 0x101), group[k & 2].vs | (group[(k & 2) + 1].vs << 16));
                }
                mma(acc[i], a, b.x, b.y);
            }
        }
    }
    const int base = ((split * gridDim.z + row) * 2 + head) * 8 + l * 2;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float d = fmaxf(norm[j], 1.e-20f);
        if (!paged && t < 4) lse[base + j] = norm[j] > 0.f ? peak[j] + log2f(d) : -CUDART_INF_F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float y;
            asm("div.full.f32 %0,%1,%2;" : "=f"(y) : "f"(acc[i / 2][2 * (i % 2) + j]), "f"(d));
            partial[(base + j) * 256 + 64 * warp + 8 * g + i / 2 + 4 * (i % 2)] = Output(y);
        }
    }
}

// Keep the 16-cell K tile byte-packed until ldmatrix distributes it to lanes.
// V stays in registers, with the four consecutive cells of its dot on one lane.
struct Tile {
    uint4 value[4][2];
    u32 ks[2], vs[2], mask;
};

__device__ __forceinline__ Tile fetch(Bank cache, int head, const int *indices, int first, Pages pages,
                                     uint4 (*keys)[16]) {
    const int lane = threadIdx.x, g = lane / 4, l = lane % 4;
    const int col = first + lane % 16;
    const int token = pages.physical(indices, col);
    const int64_t cell = int64_t(max(token, 0)) * cache.pitch + head;
    const u32 ks = token >= 0 ? cache.ks[cell] : 0;
    const u32 vs = token >= 0 ? cache.vs[cell] : 0;
    const int r = lane / 2;
    const int src = __shfl_sync(~0u, token, r);
    const auto *k = cache.k + (int64_t(max(src, 0)) * cache.pitch + head) * 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int chunk = 2 * i + lane % 2;
        const u32 dst = __cvta_generic_to_shared(keys[r] + (chunk ^ (r & 7)));
        asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;" ::
                     "r"(dst), "l"(k + chunk), "r"(src >= 0 ? 16 : 0) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    Tile tile;
    tile.mask = __ballot_sync(~0u, token >= 0);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const u32 scale = __shfl_sync(~0u, ks, g + i * 8);
        tile.ks[i] = scale | (scale << 16);
        tile.vs[i] = __shfl_sync(~0u, vs, l * 4 + 2 * i) | (__shfl_sync(~0u, vs, l * 4 + 2 * i + 1) << 16);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int from = __shfl_sync(~0u, token, 4 * l + j);
        const int64_t v = (int64_t(max(from, 0)) * cache.pitch + head) * 16 + g;
#pragma unroll
        for (int i = 0; i < 2; ++i)
            tile.value[j][i] = from >= 0 ? cache.v[v + i * 8] : uint4{};
    }
    return tile;
}

__global__ __launch_bounds__(32) void prompt_attn(const bf *q, int stride, Bank cache, const int *indices,
                                                  Pages pages, bf *out) {
    const int row = blockIdx.x, head = blockIdx.y;
    const int lane = threadIdx.x, l = lane % 4, g = lane / 4;
    indices += int64_t(row) * 2051;
    pages.select(row);
    int limit = 0;
#pragma unroll 4
    for (int i = lane; i < 2051; i += 32)
        if (indices[i] >= 0) limit = i / 16 + 1;
    const int tiles = __reduce_max_sync(~0u, limit);
    const auto *x = reinterpret_cast<const uint2 *>(q + int64_t(row) * stride + (head * 8 + g) * 256);
    uint2 query[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) query[i] = x[4 * i + l];
    __shared__ uint4 keys[16][16];
    Tile next;
    if (tiles) next = fetch(cache, head, indices, 0, pages, keys);
    float acc[16][4] = {};
    float peak[2] = {-1.e20f, -1.e20f}, norm[2] = {};
    for (int it = 0; it < tiles; ++it) {
        const Tile now = next;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        float score[4] = {};
        dot(score, query, keys, now.ks);
        if (it + 1 < tiles) {
            __syncwarp();
            next = fetch(cache, head, indices, (it + 1) * 16, pages, keys);
        }
        const bool valid[] = {bool(now.mask & (1u << g)), bool(now.mask & (256u << g))};
        float alpha[2];
        u32 b[2];
        float top[2];
        maxima(score, valid, top);
        softmax(score, valid, top, peak, norm, alpha, b);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            u32 a[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] *= alpha[j & 1];
                const int r = j & 2, half = j & 1;
                const u32 lo = reinterpret_cast<const u32 *>(&now.value[r][half])[i / 4];
                const u32 hi = reinterpret_cast<const u32 *>(&now.value[r + 1][half])[i / 4];
                a[j] = scaled_pair(__byte_perm(lo, hi, 0x0400 + (i % 4) * 0x101), now.vs[r / 2]);
            }
            mma(acc[i], a, b[0], b[1]);
        }
    }
    const int base = (row * 2 + head) * 8 + l * 2;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float d = fmaxf(norm[j % 2], 1.e-20f);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float y;
            asm("div.full.f32 %0,%1,%2;" : "=f"(y) : "f"(acc[i][j]), "f"(d));
            out[int64_t(base + j % 2) * 256 + 128 * (j / 2) + 16 * g + i] = bf(y);
        }
    }
}

using Tensor = tvm::ffi::TensorView;
inline Bank bank(Tensor k, Tensor v, Tensor ks, Tensor vs, int pitch) {
    return Bank{static_cast<const uint4 *>(k.data_ptr()), static_cast<const uint4 *>(v.data_ptr()),
                static_cast<const uint16_t *>(ks.data_ptr()), static_cast<const uint16_t *>(vs.data_ptr()), pitch};
}

inline void prompt(Tensor q, Tensor k, Tensor v, Tensor ks, Tensor vs, Tensor indices, Tensor table,
                   Tensor owners, Tensor out) {
    const Pages pages{static_cast<const int *>(table.data_ptr()), static_cast<const int *>(owners.data_ptr()),
                      int(table.stride(0)), int(table.size(1)), int(table.size(0)), int(k.size(0))};
    const auto *x = static_cast<const bf *>(q.data_ptr());
    const auto *ids = static_cast<const int *>(indices.data_ptr());
    auto *y = static_cast<bf *>(out.data_ptr());
    const auto cache = bank(k, v, ks, vs, int(ks.stride(1)));
    if (q.size(0) < 256 && table.size(0) > 1) {
        int sms;
        host::CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, q.device().device_id));
        // Two KV heads per row. Above three blocks per SM, the one-warp path hides latency better.
        if (2 * q.size(0) <= 3 * sms) {
            host::LaunchKernel(dim3(1, 2, q.size(0)), 128, q.device())(
                verify<Pages, bf>, x, int(q.stride(0)), cache, pages, ids, y, static_cast<float *>(nullptr));
            return;
        }
    }
    host::LaunchKernel(dim3(q.size(0), 2), 32, q.device())(prompt_attn, x, int(q.stride(0)), cache, ids, pages, y);
}

inline void run(Tensor q, Tensor k, Tensor v, Tensor ks, Tensor vs, Tensor gk, Tensor gv,
                Tensor gks, Tensor gvs, Tensor slots, Tensor partial, Tensor lse) {
    host::LaunchKernel(dim3(partial.size(0), 2, q.size(0)), 128, q.device())(
        verify<Bank, float>, static_cast<const bf *>(q.data_ptr()), int(q.stride(0)), bank(k, v, ks, vs, int(ks.stride(1))),
        bank(gk, gv, gks, gvs, 2), static_cast<const int *>(slots.data_ptr()),
        static_cast<float *>(partial.data_ptr()), static_cast<float *>(lse.data_ptr()));
}
} // namespace qsa_verify
