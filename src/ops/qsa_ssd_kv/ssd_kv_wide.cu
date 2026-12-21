// Wide SSD appends: one thread owns the host-visible map, a grid copies K/V, and one thread
// publishes completed blocks. The narrow fused route remains in ssd_kv_kernels.cu.
#include "ssd_kv_internal.h"

#include "core/device_launch.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::qsa_ssd_detail {
namespace {

__device__ __forceinline__ int load_i(const int* p) {
    return *reinterpret_cast<const volatile int*>(p);
}
__device__ __forceinline__ unsigned int load_u(const std::uint32_t* p) {
    return *reinterpret_cast<const volatile std::uint32_t*>(p);
}
__device__ __forceinline__ void store_i(int* p, int v) {
    *reinterpret_cast<volatile int*>(p) = v;
}
__device__ __forceinline__ void store_u(std::uint32_t* p, std::uint32_t v) {
    *reinterpret_cast<volatile std::uint32_t*>(p) = v;
}

#include "ssd_kv_append_device.cuh"

__global__ void append_map_kernel(const int* __restrict__ positions, int tokens, QsaSsdHotMap map,
                                  const int* __restrict__ reserved, int reserved_count,
                                  int* token_slots, int* reserved_used) {
    if (threadIdx.x != 0) { return; }
    int next_reserved = 0;
    for (int i = 0; i < tokens;) {
        const int b = positions[i] >> 2;
        int end = i + 1;
        while (end < tokens && (positions[end] >> 2) == b) { ++end; }
        const std::uint32_t first_off = static_cast<std::uint32_t>(positions[i] & 3);
        const std::uint32_t last_off = static_cast<std::uint32_t>(positions[end - 1] & 3);
        const int slot = qsa_ssd_append_block(map, b, first_off, last_off, positions[i], reserved,
                                              reserved_count, next_reserved);
        for (int j = i; j < end; ++j) { token_slots[j] = slot; }
        i = end;
    }
    *reinterpret_cast<volatile int*>(reserved_used) = next_reserved;
    __threadfence_system();
}

__global__ void __launch_bounds__(256)
    append_copy_bf16_kernel(const unsigned char* __restrict__ k,
                            const unsigned char* __restrict__ v,
                            const int* __restrict__ positions, int tokens,
                            QsaSsdRecordLayout layout, unsigned char* hot_base,
                            const int* __restrict__ token_slots) {
    const int heads = static_cast<int>(layout.heads);
    const int vecs_per_token = heads * 32;
    const int total_vec = tokens * vecs_per_token;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_vec;
         idx += blockDim.x * gridDim.x) {
        const int i = idx / vecs_per_token;
        const int rem = idx - i * vecs_per_token;
        const int h = rem >> 5;
        const int vec = rem & 31;
        const int slot = token_slots[i];
        if (slot < 0) { continue; }
        const int t = positions[i] & 3;
        const int d = vec * 8;
        const long long src =
            (static_cast<long long>(d) +
             static_cast<long long>(256) * (h + static_cast<long long>(heads) * i)) * 2;
        const int4 kv = *reinterpret_cast<const int4*>(k + src);
        const int4 vv = *reinterpret_cast<const int4*>(v + src);
        unsigned char* rec = hot_base + static_cast<std::uint64_t>(slot) * layout.record_bytes;
        const std::uint64_t roff =
            static_cast<std::uint64_t>(h * 4 + t) * layout.row_bytes[0] +
            static_cast<std::uint64_t>(d) * 2;
        *reinterpret_cast<int4*>(rec + layout.plane_offset[0] + roff) = kv;
        *reinterpret_cast<int4*>(rec + layout.plane_offset[1] + roff) = vv;
    }
    __threadfence_system();
}

__device__ __forceinline__ int finalize_scan(int value, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    int x = value;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, offset);
        if (lane >= offset) { x += y; }
    }
    if (lane == 31) { warp_sums[warp] = x; }
    __syncthreads();
    if (warp == 0) {
        int sum = lane < 8 ? warp_sums[lane] : 0;
#pragma unroll
        for (int offset = 1; offset < 8; offset <<= 1) {
            const int y = __shfl_up_sync(0xffu, sum, offset);
            if (lane >= offset) { sum += y; }
        }
        if (lane < 8) { warp_sums[lane] = sum; }
    }
    __syncthreads();
    total = warp_sums[7];
    const int before = x - value + (warp > 0 ? warp_sums[warp - 1] : 0);
    __syncthreads();
    return before;
}

__global__ void __launch_bounds__(256)
    append_finalize_kernel(const int* __restrict__ positions, int tokens, QsaSsdHotMap map,
                           const int* __restrict__ reserved, int reserved_count,
                           const int* __restrict__ reserved_used) {
    __shared__ int warp_sums[8];
    __shared__ int new_tail;
    __shared__ int overflow;
    const int low = positions[0] >> 2;
    const int high = positions[tokens - 1] >> 2;
    const int head = load_i(&map.control[kQsaSsdFlushHead]);
    const int cap = map.flush_capacity;
    if (threadIdx.x == 0) {
        new_tail = load_i(&map.control[kQsaSsdFlushTail]);
        overflow = 0;
    }
    __syncthreads();
    for (int low_part = low; low_part <= high; low_part += 256) {
        const int b = low_part + threadIdx.x;
        const int slot = b <= high ? load_i(&map.table[b]) : -1;
        const bool flush = slot >= 0 && load_u(&map.slot_high[slot]) == 3u;
        if (flush) { store_u(&map.slot_gen[slot], load_u(&map.slot_gen[slot]) + 1u); }
        int total = 0;
        const int at = finalize_scan(flush ? 1 : 0, warp_sums, total);
        if (flush) {
            const int position = new_tail + at;
            if (position - head < cap) {
                const int index = position % cap;
                *reinterpret_cast<volatile std::uint32_t*>(&map.flush_entries[index * 3 + 0]) =
                    static_cast<std::uint32_t>(b);
                *reinterpret_cast<volatile std::uint32_t*>(&map.flush_entries[index * 3 + 1]) =
                    static_cast<std::uint32_t>(slot);
                *reinterpret_cast<volatile std::uint32_t*>(&map.flush_entries[index * 3 + 2]) =
                    load_u(&map.slot_gen[slot]);
            } else {
                atomicOr(&overflow, 1);
            }
        }
        if (slot >= 0) { store_u(&map.slot_busy[slot], 0u); }
        __syncthreads();
        if (threadIdx.x == 0) {
            new_tail = new_tail + total < head + cap ? new_tail + total : head + cap;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (overflow != 0) { store_i(&map.control[kQsaSsdError], 2); }
        const int used = *reserved_used;
        if (used < reserved_count) {
            int fc = load_i(&map.control[kQsaSsdFreeCount]);
            for (int i = used; i < reserved_count; ++i) {
                if (fc >= 0 && fc < map.slots) {
                    store_i(&map.free_slots[fc], reserved[i]);
                    ++fc;
                }
            }
            store_i(&map.control[kQsaSsdFreeCount], fc);
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) { store_i(&map.control[kQsaSsdFlushTail], new_tail); }
}

} // namespace

void launch_append_bf16_wide(const void* k, const void* v, const void* positions, int tokens,
                             QsaSsdHotMap map, QsaSsdRecordLayout layout, unsigned char* hot_base,
                             const std::int32_t* reserved, int reserved_count,
                             std::int32_t* token_slots, cudaStream_t stream) {
    const auto* k_bytes = static_cast<const unsigned char*>(k);
    const auto* v_bytes = static_cast<const unsigned char*>(v);
    const auto* pos = static_cast<const int*>(positions);
    int* reserved_used = token_slots + kAppendBatchTokens;
    append_map_kernel<<<1, 32, 0, stream>>>(pos, tokens, map, reserved, reserved_count, token_slots,
                                            reserved_used);
    CUDA_CHECK(cudaGetLastError());
    const int vectors = tokens * static_cast<int>(layout.heads) * 32;
    const int blocks = (vectors + 255) / 256;
    append_copy_bf16_kernel<<<blocks, 256, 0, stream>>>(k_bytes, v_bytes, pos, tokens, layout,
                                                        hot_base, token_slots);
    CUDA_CHECK(cudaGetLastError());
    append_finalize_kernel<<<1, 256, 0, stream>>>(pos, tokens, map, reserved, reserved_count,
                                                 reserved_used);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::qsa_ssd_detail
