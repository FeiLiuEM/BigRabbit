// NVFP4 x BF16 expert projection, eight routes per group. One warp owns 16 output rows.
// Adapted E2M1 conversion from Basalt and Basalt-Ada fp4_cvt.cuh, MIT, Copyright (c) 2026 Jesús Gulfo.
#include <bigrabbit/utils.h>
#include <bigrabbit/utils.cuh>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <tvm/ffi/container/tensor.h>

namespace nvfp4_grouped {
using bf16 = __nv_bfloat16;
using u32 = uint32_t;

struct Params {
    const bf16 *x;
    const uint8_t *w, *scales;
    const half *gain;
    const float *weights;
    const int *slots, *routes;
    bf16 *out;
    int n, k, top;
    int64_t sw, ss, sg;
    bool routed, apply_weight;
};

#if __CUDA_ARCH__ < 1000
__device__ __forceinline__ void unpack(u32 word, half scale, u32 (&v)[4]) {
    // Ada lacks native E2M1 conversion. Each scaled value fits exactly in BF16.
    const u32 gain = __byte_perm(__float_as_uint(float(scale)), 0, 0x3232);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const u32 q = word >> (16 * i);
        // The upper byte needs the sign, the high magnitude bit and either low bit.
        const u32 index = (q >> 1) | (q & 0x1111);
        const u32 hi = __byte_perm(0x40403f00, 0xc0c0bf80, index);
        const u32 lo = __byte_perm(0xc0800000, 0xc0804000, q & 0x7777);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const u32 raw = __byte_perm(lo, hi, j ? 0x7362 : 0x5140);
            asm("fma.rn.bf16x2 %0,%1,%2,%3;"
                : "=r"(v[2 * i + j]) : "r"(raw), "r"(gain), "r"(0x80008000u));
        }
    }
}
#else
__device__ __forceinline__ void unpack(u32 word, half scale, u32 (&v)[4]) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    asm("{ .reg .b8 q<4>; mov.b32 {q0,q1,q2,q3},%4;"
        "cvt.rn.f16x2.e2m1x2 %0,q0; cvt.rn.f16x2.e2m1x2 %1,q1;"
        "cvt.rn.f16x2.e2m1x2 %2,q2; cvt.rn.f16x2.e2m1x2 %3,q3; }"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(word));
#else
    // E2M1 fits entirely in the high byte of a half, including signed zero.
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const u32 q = word >> (16 * i);
        const u32 sign = __byte_perm(0, 0x80, (q >> 1) & 0x4444);
        const u32 hi = __byte_perm(0x3e3c3800, 0x46444240, q & 0x7777) | sign;
        v[2 * i] = __byte_perm(hi, 0, 0x1404);
        v[2 * i + 1] = __byte_perm(hi, 0, 0x3424);
    }
#endif
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        // Each finite E2M1 x E4M3 product is exact in both half and float.
        asm("{ .reg .b16 lo,hi; .reg .f32 a,b; mov.b32 {lo,hi},%1;"
            "fma.rn.f32.f16 a,lo,%2,0f80000000; fma.rn.f32.f16 b,hi,%2,0f80000000;"
            "cvt.rn.bf16x2.f32 %0,b,a; }"
            : "=r"(v[i]) : "r"(v[i]), "h"(__half_as_ushort(scale)));
    }
}
#endif

__device__ __forceinline__ half factor(uint8_t bits) {
    return half(__nv_cvt_fp8_to_halfraw(bits, __NV_E4M3));
}

__device__ __forceinline__ void dot(float (&sum)[4], const u32 (&lo)[4], const u32 (&hi)[4], const uint4 x) {
#pragma unroll
    for (int i = 0; i < 4; i += 2) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
            : "r"(lo[i]), "r"(hi[i]), "r"(lo[i + 1]), "r"(hi[i + 1]), "r"(i ? x.z : x.x), "r"(i ? x.w : x.y));
    }
}

template <int Alignment>
struct alignas(Alignment) Input {
    uint4 lo, hi;
};

template <bool Short>
__device__ __forceinline__ uint2 read_codes(const uint2 *ptr) {
#if __CUDA_ARCH__ == 1200
    // A one-pass Blackwell grid is faster without speculative reads of adjacent sectors.
    if constexpr (Short) return __ldcs(ptr);
#endif
    uint2 value;
    asm("ld.global.cs.L2::128B.v2.u32 {%0,%1}, [%2];" : "=r"(value.x), "=r"(value.y) : "l"(ptr));
    return value;
}

template <bool Silu, int Alignment, int Count, bool Short = false, bool Direct = false>
__device__ __forceinline__ bool project(Params p, int group, int tile_id = blockIdx.y) {
    const int g = threadIdx.x / 4, lane = threadIdx.x % 4;
    const int width = Silu ? p.n / 2 : p.n;
    const int step = Silu ? width : 8;
    const int row = (Silu ? 8 : 16) * tile_id + g;
    const int slot = p.slots[group];
    int dst[Count][2];
    float weight[Count][2];
    const Input<Alignment> *x[Count];
#pragma unroll
    for (int c = 0; c < Count; ++c) {
        int input;
        if constexpr (Direct) {
            // One vote covers all four top-8 rows. Every eighth match starts a tile,
            // including the masked routes whose outputs must still be zeroed.
            const u32 matches = __ballot_sync(~0u, threadIdx.x < gridDim.x && p.slots[threadIdx.x] == slot);
            if (__popc(matches & ((1u << group) - 1)) % 8) return false;
            input = __fns(matches, group, g + 1);
        } else {
            input = p.routes[8 * (group + c) + g];
        }
        const int first = __shfl_sync(0xffffffff, input, 0);
        // Masked routes need zeros. Only the unassigned suffix has no route at all.
        if (slot < 0 && first < 0) return false;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            dst[c][j] = __shfl_sync(0xffffffff, input, 4 * (2 * lane + j));
            weight[c][j] = p.apply_weight && slot >= 0 && dst[c][j] >= 0 ? p.weights[dst[c][j]] : 1.0f;
        }
        // Padding shares the first active row's cache lines.
        u32 src = max(0, input < 0 ? first : input);
        if (!p.routed) src /= u32(p.top);
        x[c] = reinterpret_cast<const Input<Alignment> *>(p.x + src * p.k);
    }

    float lo = 0.0f, hi = 0.0f;
    float sum[Count][4] = {};
    if (slot >= 0) {
        const auto *gain = p.gain + slot * p.sg + row;
        lo = float(gain[0]);
        hi = float(gain[step]);
        const int offset = step * (p.k / 16);
        const auto *w = reinterpret_cast<const uint2 *>(p.w + slot * p.sw + row * (p.k / 2));
        const auto *s = p.scales + slot * p.ss + row * (p.k / 16);

        // Each lane reads a complete scaled group. Permute the same K positions
        // in both operands so four lanes issue four consecutive k16 products.
#pragma unroll 4
        for (int i = lane; i < p.k / 16; i += 4) {
            Input<Alignment> tile[Count];
#pragma unroll
            for (int c = 0; c < Count; ++c) tile[c] = x[c][i];
            const uint2 low = read_codes<Short>(w + i), high = read_codes<Short>(w + offset + i);
            const half ds0 = factor(s[i]), ds1 = factor(s[offset + i]);
            u32 a[4], b[4];
            unpack(low.x, ds0, a);
            unpack(high.x, ds1, b);
#pragma unroll
            for (int c = 0; c < Count; ++c) dot(sum[c], a, b, tile[c].lo);
            unpack(low.y, ds0, a);
            unpack(high.y, ds1, b);
#pragma unroll
            for (int c = 0; c < Count; ++c) dot(sum[c], a, b, tile[c].hi);
        }
    }
#pragma unroll
    for (int q = 0; q < Count * 2; ++q) {
        const int c = q / 2, j = q % 2;
        const int route = dst[c][j];
        if (route >= 0) {
            auto *out = p.out + route * width + row;
            const bf16 a(sum[c][j] * lo * weight[c][j]), b(sum[c][j + 2] * hi * weight[c][j]);
            if constexpr (Silu) {
                // Keep both BF16 roundings at the original projection boundary.
                const float gate = float(a);
                out[0] = bf16(__fdividef(gate, 1.0f + __expf(-gate)) * float(b));
            } else {
                out[0] = a;
                out[8] = b;
            }
        }
    }
    return true;
}

template <bool Silu, int Alignment>
__global__ __launch_bounds__(32) void grouped(Params p, int groups) {
    int group = blockIdx.x, tile = blockIdx.y;
#if __CUDA_ARCH__ == 890
    // Keep adjacent output tiles of the same expert together on two-pass Ada grids.
    if (groups <= 64 && gridDim.x == 32 && gridDim.y % 32 == 0) {
        group = blockIdx.y % 32;
        tile = (blockIdx.y & ~31) + blockIdx.x;
    }
#endif
    for (int i = group; i < groups; i += gridDim.x) {
#if __CUDA_ARCH__ >= 1000
        // As in Basalt expert_tma.cuh, unpack weights once for two eight-column tiles.
        const int peer = i ^ 1;
        if (peer < groups && p.slots[i] >= 0 && p.slots[i] == p.slots[peer]) {
            if (i < peer) project<Silu, Alignment, 2>(p, i);
            continue;
        }
#endif
        if (!project<Silu, Alignment, 1>(p, i, tile)) break;
    }
}

template <bool Silu, bool Direct = false>
__global__ __launch_bounds__(32) void short_grouped(Params p) {
    // A short top-8 block fits in one pass. Keep the hot loop's strides constant.
    p.k = Silu ? 2048 : 512;
    p.n = Silu ? 1024 : 2048;
    p.top = 8;
    p.routed = !Silu;
    p.apply_weight = !Silu;
    project<Silu, 32, 1, true, Direct>(p, blockIdx.x);
}

using Tensor = tvm::ffi::TensorView;
inline void run(Tensor x, Tensor w, Tensor scales, Tensor gain, Tensor weights, Tensor slots,
                tvm::ffi::Optional<Tensor> routes, Tensor out, bool routed, bool apply_weight, int blocks) {
    const Params p{static_cast<const bf16 *>(x.data_ptr()),
                   static_cast<const uint8_t *>(w.data_ptr()),
                   static_cast<const uint8_t *>(scales.data_ptr()),
                   static_cast<const half *>(gain.data_ptr()),
                   static_cast<const float *>(weights.data_ptr()),
                   static_cast<const int *>(slots.data_ptr()),
                   routes.has_value() ? static_cast<const int *>(routes.value().data_ptr()) : nullptr,
                   static_cast<bf16 *>(out.data_ptr()),
                   int(w.size(1)),
                   int(x.size(1)),
                   int(weights.size(1)),
                   w.stride(0),
                   scales.stride(0),
                   gain.stride(0),
                   routed,
                   apply_weight};
    const bool silu = !routed && out.size(out.ndim() - 1) * 2 == p.n;
    const bool fixed = slots.numel() == blocks && blocks <= 64 && p.top == 8 && uintptr_t(p.x) % 32 == 0
        && ((silu && !apply_weight && p.n == 1024 && p.k == 2048)
            || (routed && apply_weight && p.n == 2048 && p.k == 512));
    if (!p.routes) host::RuntimeCheck(fixed && blocks <= 32, "direct routing requires one top-8 warp");
    if (fixed) {
        auto kernel = silu ? short_grouped<true> : short_grouped<false>;
        if (!p.routes) kernel = silu ? short_grouped<true, true> : short_grouped<false, true>;
        host::LaunchKernel(dim3(blocks, p.n / 16), 32, x.device())(kernel, p);
        return;
    }
    const auto kernel = uintptr_t(p.x) % 32
        ? (silu ? grouped<true, 16> : grouped<false, 16>)
        : (silu ? grouped<true, 32> : grouped<false, 32>);
    host::LaunchKernel(dim3(blocks, p.n / 16), 32, x.device())(kernel, p, int(slots.numel()));
}

} // namespace nvfp4_grouped
