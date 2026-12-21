#pragma once

#include "ninfer/ops/qsa_ssd_kv.h"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace ninfer::ops::qsa_ssd_detail {

inline constexpr int kRequestSlots = 32;
inline constexpr int kAppendBatchTokens = 1024;
inline constexpr int kAppendNarrowTokens = 16;

// One mailbox slot: the host fills lane/layer/tokens/stride and launches the collect kernel; the
// kernel writes count/first/error/ids then publishes state=2 with a system fence; the worker
// prefetches and publishes state=3; the host consumes and returns it to state=0.
struct RequestSlot {
    std::uint32_t state = 0; // 0 free, 1 host filling, 2 ready for worker, 3 done
    std::uint32_t lane  = 0;
    std::uint32_t layer = 0;
    std::uint32_t tokens = 0;
    std::uint32_t stride = 0;
    std::uint32_t count  = 0;
    std::int32_t first   = 0;
    std::int32_t error   = 0;
    std::int32_t pad     = 0;
    std::int32_t ids[1]; // variable-length tail (ids_capacity ints)
};
inline constexpr std::size_t kRequestHeaderBytes = offsetof(RequestSlot, ids);

void launch_collect(const void* selected, const void* counts, const void* first_word, int tokens,
                    int stride, RequestSlot* slot, int ids_capacity, cudaStream_t stream);

// `reserved` is a pinned host array of `reserved_count` slot ids the host popped from the free
// stack for this append; the kernel consumes one per new block and returns the unused ones.
void launch_append_bf16(const void* k, const void* v, const void* positions, int tokens,
                        QsaSsdHotMap map, QsaSsdRecordLayout layout, unsigned char* hot_base,
                        const std::int32_t* reserved, int reserved_count, cudaStream_t stream);

void launch_gather_bf16(const unsigned char* const* sources, int first_block, int blocks,
                        QsaSsdRecordLayout layout,
                        void* k, void* v, cudaStream_t stream);

// Wide route: token_slots has kAppendBatchTokens entries followed by one reserved-used word.
void launch_append_bf16_wide(const void* k, const void* v, const void* positions, int tokens,
                             QsaSsdHotMap map, QsaSsdRecordLayout layout, unsigned char* hot_base,
                             const std::int32_t* reserved, int reserved_count,
                             std::int32_t* token_slots, cudaStream_t stream);

} // namespace ninfer::ops::qsa_ssd_detail
