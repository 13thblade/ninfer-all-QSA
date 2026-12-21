// The QSA SSD tier's device side: selection collection, block append into the pinned hot pool,
// and the flush-queue publication. The host worker and the pinned maps live in ssd_kv.cpp.
//
// Host/device handoff is single-sided: while an append kernel runs for a (lane, layer), the host
// marks the layer busy and neither host thread touches its map or hot slots; the kernel is the
// only writer, using volatile stores, and publishes with a system fence before it retires. The
// host waits on the layer's CUDA event before it touches the map again. No host/device spinlock
// or concurrent atomic RMW on pinned memory is used (PCIe system atomics from the GPU are not
// atomic against host cache-line RMWs on this platform).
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

__global__ void collect_kernel(const int* __restrict__ selected, const int* __restrict__ counts,
                               const int* __restrict__ first_word, int tokens, int stride,
                               RequestSlot* slot, int ids_capacity) {
    __shared__ unsigned int next;
    __shared__ int first;
    __shared__ int error;
    if (threadIdx.x == 0) {
        next = 0;
        first = *first_word;
        error = 0;
    }
    __syncthreads();
    const int low  = first >> 2;
    const int high = (first + tokens - 1) >> 2;
    for (int q = 0; q < tokens; ++q) {
        const int count = counts[q];
        const int* list = selected + static_cast<long long>(q) * stride;
        for (int i = threadIdx.x; i < count; i += blockDim.x) {
            const int b = list[i];
            if (b < low || b > high) {
                const unsigned int at = atomicAdd(&next, 1u);
                if (at < static_cast<unsigned int>(ids_capacity)) {
                    slot->ids[at] = b;
                } else {
                    atomicOr(&error, 1);
                }
            }
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        slot->count = next < static_cast<unsigned int>(ids_capacity)
                          ? next
                          : static_cast<unsigned int>(ids_capacity);
        slot->first = first;
        slot->error = error;
        __threadfence_system();
        *reinterpret_cast<volatile std::uint32_t*>(&slot->state) = 2u;
    }
}

// One CTA appends the BF16 rows of `tokens` consecutive positions into the hot pool. Thread 0
// updates the map (the host is excluded for the whole kernel), then all threads copy 16-byte K/V
// vectors into the record's per-slot plane order. At the end thread 0 queues every touched
// complete block for the SSD flush, returns unused reserved slots and publishes the flush tail.
__global__ void __launch_bounds__(128)
    append_bf16_kernel(const unsigned char* __restrict__ k, const unsigned char* __restrict__ v,
                       const int* __restrict__ positions, int tokens, QsaSsdHotMap map,
                       QsaSsdRecordLayout layout, unsigned char* hot_base,
                       const int* __restrict__ reserved, int reserved_count) {
    __shared__ int s_slots[256];
    const int heads     = static_cast<int>(layout.heads);
    const int row_bytes = static_cast<int>(layout.row_bytes[0]);
    const int first     = positions[0];
    const int last      = positions[tokens - 1];
    int next_reserved   = 0;
    for (int base = 0; base < tokens; base += 256) {
        const int n = tokens - base < 256 ? tokens - base : 256;
        if (threadIdx.x == 0) {
            for (int i = 0; i < n; ++i) {
                const int pos = positions[base + i];
                const int b   = pos >> 2;
                const std::uint32_t off = static_cast<std::uint32_t>(pos & 3);
                int slot = load_i(&map.table[b]);
                if (slot < 0) {
                    if (off != 0) {
                        // A block written mid-record is never evicted (the guard window and the
                        // partial-block rule keep it resident), so this is an invariant break.
                        printf("[append] error4 block %d off %u pos %d\n", b, off, pos);
                        store_i(&map.control[kQsaSsdError], 4);
                        s_slots[i] = -1;
                        continue;
                    }
                    if (next_reserved >= reserved_count) {
                        printf("[append] error1 block %d pos %d reserved %d\n", b, pos,
                               reserved_count);
                        store_i(&map.control[kQsaSsdError], 1);
                        s_slots[i] = -1;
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
                    // SIEVE: a new block enters at the FIFO head with visited = 0.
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
                    // Re-writing a resident block (a rejected draft's position): bump the
                    // generation so a queued flush entry for the old bytes is ignored.
                    store_u(&map.slot_dirty[slot], 1u);
                    store_u(&map.slot_busy[slot], 1u);
                    store_u(&map.slot_gen[slot], load_u(&map.slot_gen[slot]) + 1u);
                    store_u(&map.slot_visited[slot], 1u);
                    if (off > load_u(&map.slot_high[slot])) {
                        store_u(&map.slot_high[slot], off);
                    }
                }
                s_slots[i] = slot;
            }
        }
        __syncthreads();
        const int vecs_per_token = heads * 32; // 32 x 16 bytes = 512-byte BF16 row
        const int total_vec      = n * vecs_per_token;
        for (int idx = threadIdx.x; idx < total_vec; idx += blockDim.x) {
            const int vec = idx & 31;
            const int tmp = idx >> 5;
            const int h   = tmp % heads;
            const int i   = tmp / heads;
            const int slot = s_slots[i];
            if (slot < 0) { continue; }
            const int pos = positions[base + i];
            const int t   = pos & 3;
            const int d   = vec * 8;
            const long long src =
                (static_cast<long long>(d) +
                 static_cast<long long>(256) * (h + static_cast<long long>(heads) * (base + i))) *
                2;
            const int4 kv = *reinterpret_cast<const int4*>(k + src);
            const int4 vv = *reinterpret_cast<const int4*>(v + src);
            unsigned char* rec =
                hot_base + static_cast<std::uint64_t>(slot) * layout.record_bytes;
            const std::uint64_t roff =
                static_cast<std::uint64_t>(h * 4 + t) * row_bytes + static_cast<std::uint64_t>(d) * 2;
            *reinterpret_cast<int4*>(rec + layout.plane_offset[0] + roff) = kv;
            *reinterpret_cast<int4*>(rec + layout.plane_offset[1] + roff) = vv;
        }
        __syncthreads();
    }
    __threadfence_system();
    if (threadIdx.x == 0) {
        int new_tail   = load_i(&map.control[kQsaSsdFlushTail]);
        const int head = load_i(&map.control[kQsaSsdFlushHead]);
        const int cap  = map.flush_capacity;
        const int low  = first >> 2;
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
                    store_i(&map.control[kQsaSsdError], 2); // flush ring overflow
                }
            }
        }
        for (int b = low; b <= high; ++b) {
            const int slot = load_i(&map.table[b]);
            if (slot >= 0) { store_u(&map.slot_busy[slot], 0u); }
        }
        if (next_reserved < reserved_count) {
            int fc = load_i(&map.control[kQsaSsdFreeCount]);
            for (int i = next_reserved; i < reserved_count; ++i) {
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
    __threadfence_system();
}

} // namespace

void launch_collect(const void* selected, const void* counts, const void* first_word, int tokens,
                    int stride, RequestSlot* slot, int ids_capacity, cudaStream_t stream) {
    collect_kernel<<<1, 256, 0, stream>>>(static_cast<const int*>(selected),
                                         static_cast<const int*>(counts),
                                         static_cast<const int*>(first_word), tokens, stride, slot,
                                         ids_capacity);
    CUDA_CHECK(cudaGetLastError());
}

void launch_append_bf16(const void* k, const void* v, const void* positions, int tokens,
                        QsaSsdHotMap map, QsaSsdRecordLayout layout, unsigned char* hot_base,
                        const std::int32_t* reserved, int reserved_count, cudaStream_t stream) {
    append_bf16_kernel<<<1, 128, 0, stream>>>(
        static_cast<const unsigned char*>(k), static_cast<const unsigned char*>(v),
        static_cast<const int*>(positions), tokens, map, layout, hot_base, reserved,
        reserved_count);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::qsa_ssd_detail
