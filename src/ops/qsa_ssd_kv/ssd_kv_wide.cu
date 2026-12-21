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

__global__ void append_map_kernel(const int* __restrict__ positions, int tokens, QsaSsdHotMap map,
                                  const int* __restrict__ reserved, int reserved_count,
                                  int* token_slots, int* reserved_used) {
    if (threadIdx.x != 0) { return; }
    int next_reserved = 0;
    for (int i = 0; i < tokens; ++i) {
        const int pos = positions[i];
        const int b = pos >> 2;
        const std::uint32_t off = static_cast<std::uint32_t>(pos & 3);
        int slot = load_i(&map.table[b]);
        if (slot < 0) {
            if (off != 0) {
                printf("[append] error4 block %d off %u pos %d\n", b, off, pos);
                store_i(&map.control[kQsaSsdError], 4);
                token_slots[i] = -1;
                continue;
            }
            if (next_reserved >= reserved_count) {
                printf("[append] error1 block %d pos %d reserved %d\n", b, pos, reserved_count);
                store_i(&map.control[kQsaSsdError], 1);
                token_slots[i] = -1;
                continue;
            }
            slot = reserved[next_reserved++];
            store_i(&map.slot_block[slot], b);
            store_u(&map.slot_dirty[slot], 1u);
            store_u(&map.slot_complete[slot], 0u);
            store_u(&map.slot_high[slot], 0u);
            store_u(&map.slot_busy[slot], 1u);
            store_u(&map.slot_gen[slot], load_u(&map.slot_gen[slot]) + 1u);
            store_i(&map.table[b], slot);
            store_u(&map.slot_visited[slot], 0u);
            store_i(&map.slot_prev[slot], -1);
            const int sieve_head = load_i(&map.control[kQsaSsdSieveHead]);
            store_i(&map.slot_next[slot], sieve_head);
            if (sieve_head >= 0) {
                store_i(&map.slot_prev[sieve_head], slot);
            } else {
                store_i(&map.control[kQsaSsdSieveTail], slot);
            }
            store_i(&map.control[kQsaSsdSieveHead], slot);
            const int frontier = load_i(&map.control[kQsaSsdFrontierBlock]);
            if (b > frontier) { store_i(&map.control[kQsaSsdFrontierBlock], b); }
        } else {
            store_u(&map.slot_dirty[slot], 1u);
            store_u(&map.slot_busy[slot], 1u);
            store_u(&map.slot_gen[slot], load_u(&map.slot_gen[slot]) + 1u);
            store_u(&map.slot_visited[slot], 1u);
            if (off > load_u(&map.slot_high[slot])) {
                store_u(&map.slot_high[slot], off);
            }
        }
        token_slots[i] = slot;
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

__global__ void append_finalize_kernel(const int* __restrict__ positions, int tokens,
                                       QsaSsdHotMap map, const int* __restrict__ reserved,
                                       int reserved_count, const int* __restrict__ reserved_used) {
    if (threadIdx.x != 0) { return; }
    const int first = positions[0];
    const int last = positions[tokens - 1];
    int new_tail = load_i(&map.control[kQsaSsdFlushTail]);
    const int head = load_i(&map.control[kQsaSsdFlushHead]);
    const int cap = map.flush_capacity;
    const int low = first >> 2;
    const int high = last >> 2;
    for (int b = low; b <= high; ++b) {
        const int slot = load_i(&map.table[b]);
        if (slot < 0) { continue; }
        if (load_u(&map.slot_high[slot]) == 3u) {
            const std::uint32_t gen = load_u(&map.slot_gen[slot]) + 1u;
            store_u(&map.slot_gen[slot], gen);
            if (new_tail - head < cap) {
                const int at = new_tail % cap;
                *reinterpret_cast<volatile std::uint32_t*>(&map.flush_entries[at * 3 + 0]) =
                    static_cast<std::uint32_t>(b);
                *reinterpret_cast<volatile std::uint32_t*>(&map.flush_entries[at * 3 + 1]) =
                    static_cast<std::uint32_t>(slot);
                *reinterpret_cast<volatile std::uint32_t*>(&map.flush_entries[at * 3 + 2]) =
                    gen;
                ++new_tail;
            } else {
                store_i(&map.control[kQsaSsdError], 2);
            }
        }
    }
    for (int b = low; b <= high; ++b) {
        const int slot = load_i(&map.table[b]);
        if (slot >= 0) { store_u(&map.slot_busy[slot], 0u); }
    }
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
    __threadfence_system();
    store_i(&map.control[kQsaSsdFlushTail], new_tail);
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
    append_finalize_kernel<<<1, 32, 0, stream>>>(pos, tokens, map, reserved, reserved_count,
                                                 reserved_used);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::qsa_ssd_detail
