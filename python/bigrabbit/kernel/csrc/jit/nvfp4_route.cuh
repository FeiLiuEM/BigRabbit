// The eight-route projection consumes groups in ascending slot and source-row order.
#include <bigrabbit/utils.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda/functional>
#include <tvm/ffi/container/tensor.h>

namespace nvfp4_route {
template <int Threads>
__global__ void group(const int *ids, int64_t stride, int n, int *slots, int *rows) {
    using Sort = cub::BlockRadixSort<unsigned, Threads, 4>;
    using Scan = cub::BlockScan<int, Threads, cub::BLOCK_SCAN_WARP_SCANS>;
    __shared__ union {
        typename Sort::TempStorage sort;
        typename Scan::TempStorage scan;
    } temp;
    __shared__ unsigned sorted[Threads * 4];

    for (int i = threadIdx.x; i < n; i += Threads) slots[i] = -1;
    for (int i = threadIdx.x; i < 2 * n; i += Threads)
        reinterpret_cast<int4 *>(rows)[i] = make_int4(-1, -1, -1, -1);

    // Stable radix passes ignore the low 11 bits carrying the original route.
    // Unsigned -1 sorts last, ahead of padding with the same key.
    unsigned key[4];
    bool wide = false;
    const int base = threadIdx.x * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = base + i;
        const int slot = t < n ? ids[t * stride] : -1;
        key[i] = (unsigned(slot) << 11) | t;
        wide |= slot >= 0xffff;
    }
    // Keep 0xffff above all live slots so masked routes still sort last.
    const int end_bit = __syncthreads_or(wide) ? 32 : 27;
    Sort(temp.sort).Sort(key, 11, end_bit);
#pragma unroll
    for (int i = 0; i < 4; ++i) sorted[base + i] = key[i] >> 11;
    __syncthreads();

    // Within each run of equal slots every eighth row starts a new group.
    int head[4], first[4], lead[4], block[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = base + i;
        head[i] = t && sorted[t - 1] != (key[i] >> 11) ? t : 0;
    }
    Scan(temp.scan).InclusiveScan(head, first, cuda::maximum<>{});
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) lead[i] = (base + i - first[i]) % 8 == 0;
    Scan(temp.scan).InclusiveSum(lead, block);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (base + i >= n) break;
        const int b = block[i] - 1;
        if (lead[i]) slots[b] = int(key[i]) >> 11;
        rows[8 * b + (base + i - first[i]) % 8] = key[i] & 2047;
    }
}

using Tensor = tvm::ffi::TensorView;
inline void route(Tensor ids, Tensor slots, Tensor rows) {
    const int n = ids.numel();
    const int threads = n <= 1024 ? 256 : 512;
    host::LaunchKernel(1, threads, ids.device())(
        threads == 256 ? group<256> : group<512>, static_cast<const int *>(ids.data_ptr()),
        ids.stride(0), n, static_cast<int *>(slots.data_ptr()), static_cast<int *>(rows.data_ptr()));
}

template <int Routes>
__global__ void partition_groups(const int *ids, const int *missing, const int64_t *num_missing,
                      const int *owner, int first_id, int experts, int n, int capacity,
                      int *slots, int4 *rows) {
    __shared__ int count[1024], first[1024], used[2];
    __shared__ bool late[1024];
    const int t = threadIdx.x;
    int slot[Routes], expert[Routes], rank[Routes];
#pragma unroll
    for (int i = 0; i < Routes; ++i) {
        const int r = t + i * blockDim.x;
        slot[i] = r < n ? ids[r] : -1;
        expert[i] = slot[i] < 0 ? experts : owner[slot[i]] - first_id;
    }
    count[t] = 0;
    late[t] = false;
    if (t < 2) used[t] = 0;
    for (int b = t; b < capacity; b += blockDim.x) {
        slots[b] = slots[b + capacity] = -1;
        const int4 empty = make_int4(-1, -1, -1, -1);
#pragma unroll
        for (int i = 0; i < 4; ++i) rows[b + i * capacity] = empty;
    }
    __syncthreads();

    // Group order is local to the projection. Each route writes its original output row.
    if (t < *num_missing) late[missing[t]] = true;
#pragma unroll
    for (int i = 0; i < Routes; ++i)
        rank[i] = t + i * blockDim.x < n ? atomicAdd(count + expert[i], 1) : -1;
    __syncthreads();
    if (count[t]) {
        const int phase = late[t];
        first[t] = phase * capacity + atomicAdd(used + phase, (count[t] + 7) / 8);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Routes; ++i) {
        if (rank[i] < 0) continue;
        const int block = first[expert[i]] + rank[i] / 8;
        if (rank[i] % 8 == 0) slots[block] = slot[i];
        reinterpret_cast<int *>(rows)[8 * block + rank[i] % 8] = t + i * blockDim.x;
    }
}

inline void partition(Tensor ids, Tensor missing, Tensor num_missing, Tensor owner, int first_id,
                  int experts, Tensor slots, Tensor rows) {
    const int n = ids.numel();
    const int threads = (max(n <= 1024 ? n : (n + 1) / 2, experts + 1) + 31) / 32 * 32;
    host::LaunchKernel(1, threads, ids.device())(
        n <= 1024 ? partition_groups<1> : partition_groups<2>,
        static_cast<const int *>(ids.data_ptr()), static_cast<const int *>(missing.data_ptr()),
        static_cast<const int64_t *>(num_missing.data_ptr()), static_cast<const int *>(owner.data_ptr()),
        first_id, experts, n, int(slots.size(1)), static_cast<int *>(slots.data_ptr()),
        static_cast<int4 *>(rows.data_ptr()));
}
} // namespace nvfp4_route
