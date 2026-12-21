#pragma once

#include "core/paged_kv_view.h"
#include "core/tensor.h"
#include "ninfer/ops/kv_stream.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ninfer::ops {

// The SSD-backed KV tier of the QSA sparse branch (--hostKV-resident): the full-attention layers
// after L03 keep their authoritative KV in one append-only file per (lane, layer) on a disk
// filesystem, with a pinned host hot pool per (lane, layer) in front of it. A lookahead selection
// published three layers early is turned into a host prefetch of the missing 4-token blocks into
// the hot pool, which the target layer then resolves into the GPU stream pool.
//
// Block unit: kKvStreamPageTokens = 4 tokens, matching the QSA indexer block and the GPU stream
// pool slot. Record layout: every plane of a 4-token block in the pool's per-slot plane order
// ([heads][4 tokens][leading]), planes 512-byte aligned, record padded to kQsaSsdRecordAlign.
inline constexpr std::int32_t kQsaSsdBlockTokens = kKvStreamPageTokens;
inline constexpr std::uint64_t kQsaSsdRecordAlign = 512;
// Default directory for the per-(lane, layer) KV files; it must be on a disk filesystem.
inline constexpr const char* kQsaSsdDefaultDirectory = "/var/tmp/ninfer-kv-ssd";
// The pool size --hostKV-resident selects when given "auto".
inline constexpr std::uint32_t kQsaSsdDefaultHostPositions = 32768;

// Control words of a hot-pool map (pinned host memory, shared by the CPU and the GPU kernels).
enum QsaSsdControl : int {
    kQsaSsdHand          = 0,  // CLOCK hand
    kQsaSsdFreeCount     = 1,  // entries in free_slots
    kQsaSsdFrontierBlock = 2,  // highest block any append has written
    kQsaSsdError         = 3,  // sticky GPU-side error code
    kQsaSsdRound         = 4,  // prefetch round (slot_ref == round means referenced)
    kQsaSsdFlushHead     = 5,  // flush ring consumer index (worker)
    kQsaSsdFlushTail     = 6,  // flush ring producer index (GPU)
    kQsaSsdFlushedMax    = 7,  // one past the highest block written to the file (worker)
    kQsaSsdLock          = 8,  // system-scope spin lock between GPU append and host worker
    kQsaSsdSieveHead     = 9,  // SIEVE FIFO head (newest inserted slot, -1 empty)
    kQsaSsdSieveTail     = 10, // SIEVE FIFO tail (oldest slot, -1 empty)
    kQsaSsdSieveHand     = 11, // SIEVE eviction hand (scans tail -> head, -1 wraps to tail)
    kQsaSsdControlWords  = 32,
};

// One (lane, layer) hot-pool map. All pointers name pinned host memory the device also addresses
// (UVA), except `flush_entries` which is a pinned ring of {block, slot, gen} triples.
struct QsaSsdHotMap {
    std::int32_t* table           = nullptr; // [blocks] block -> slot, -1 missing, -2 claiming
    std::int32_t* slot_block      = nullptr; // [slots] slot -> block, -1 free
    std::uint32_t* slot_dirty     = nullptr; // [slots] 1 = not yet on the file
    std::uint32_t* slot_complete  = nullptr; // [slots] 1 = every token of the block written
    std::uint32_t* slot_high      = nullptr; // [slots] highest token offset written (0..3)
    std::uint32_t* slot_gen       = nullptr; // [slots] completion generation
    std::uint32_t* slot_ref       = nullptr; // [slots] prefetch round that referenced the slot
    std::uint32_t* slot_busy      = nullptr; // [slots] 1 while an append kernel writes the slot
    std::uint32_t* slot_visited   = nullptr; // [slots] SIEVE visited bit (1 = referenced since last scan)
    std::int32_t* slot_prev       = nullptr; // [slots] SIEVE FIFO link toward newer (head)
    std::int32_t* slot_next       = nullptr; // [slots] SIEVE FIFO link toward older (tail)
    std::int32_t* free_slots      = nullptr; // [slots] free stack
    std::int32_t* control         = nullptr; // [kQsaSsdControlWords]
    std::uint32_t* flush_entries  = nullptr; // [flush_capacity * 3] {block, slot, gen}
    std::int32_t blocks           = 0;
    std::int32_t slots            = 0;
    std::int32_t flush_capacity   = 0;
};

// Bytes of one map, and the map laid out in `memory` (256-byte aligned, that many bytes).
[[nodiscard]] std::size_t qsa_ssd_hot_map_bytes(std::int32_t blocks, std::int32_t slots,
                                                std::int32_t flush_capacity);
[[nodiscard]] QsaSsdHotMap qsa_ssd_hot_map(void* memory, std::int32_t blocks, std::int32_t slots,
                                           std::int32_t flush_capacity);

// Geometry of one SSD block record, derived from the GPU stream pool's storage and shape. Only
// BF16 KV is implemented for now; other storages (with scale planes) throw with a clear message.
struct QsaSsdRecordLayout {
    std::uint32_t heads        = 0;
    std::uint32_t plane_count  = 0;
    std::uint32_t plane_offset[4] = {0, 0, 0, 0};
    std::uint32_t plane_bytes[4]  = {0, 0, 0, 0};
    std::uint32_t row_bytes[4]    = {0, 0, 0, 0};
    std::uint64_t record_bytes    = 0;
};
[[nodiscard]] QsaSsdRecordLayout qsa_ssd_record_layout(const PagedKVLayerView& pool);

// The fused heterogeneous stage: GPU collect/append/resolve kernels + one CPU I/O worker + pinned
// mailbox and flush rings. A single CUDA kernel cannot issue NVMe I/O on GeForce (no GDS), so the
// operator is this host+device pipeline, overlapped with the three GDN layers between selection
// and the target attention layer.
class QsaSsdTier {
public:
    struct Config {
        std::uint32_t lanes = 1;
        std::uint32_t layers = 0; // full-attention layers; layer 0 (L03) stays on the host copy
        std::uint32_t capacity = 0;
        std::uint32_t host_resident_positions = 0;
        std::uint32_t pages = 0;         // 64-token pages of --max-context
        std::uint32_t heads = 0;         // KV heads
        std::uint32_t block_budget = 512; // indexer selection width (selected.ne[0])
        std::uint32_t max_tokens = 16;   // widest resolved call (kKvStreamMaxTokens)
        // The hot pool holds ceil(host_resident_positions / 4) slots; at least 128 positions
        // (32 slots) are required so a 64-token append batch plus the eviction guard fit.
        std::string directory;
        Tensor identity;                 // device I32 [pages], identity block table
        PagedKVLayerView pool_template;  // geometry and storage of every GPU stream pool
    };
    struct LayerInit {
        std::uint32_t lane  = 0;
        std::uint32_t layer = 0; // full_attention_index (>= 1)
        PagedKVLayerView pool;   // this (lane, layer)'s GPU stream pool view
    };
    struct Stats {
        std::uint64_t prefetch_requests = 0;
        std::uint64_t prefetch_blocks   = 0; // blocks read from SSD into the hot pool
        std::uint64_t prefetch_hits     = 0; // selected blocks already resident
        std::uint64_t flushed_blocks    = 0; // records written to the SSD files
        std::uint64_t evictions         = 0;
        std::uint64_t prefetch_ns       = 0; // worker claim, I/O and publication time
        std::uint64_t prefetch_wait_ns  = 0; // exposed wait on the execution thread
    };

    // Host bytes the tier pins: hot pools, maps, staging, mailboxes and wide-append bookkeeping.
    // Throws on unsupported geometry/storage. `staging_bytes` receives both per-lane buffers.
    [[nodiscard]] static std::uint64_t pinned_bytes(const Config& config,
                                                    std::uint64_t* staging_bytes = nullptr);

    QsaSsdTier(const Config& config, std::vector<LayerInit> layers);
    ~QsaSsdTier();
    QsaSsdTier(const QsaSsdTier&)            = delete;
    QsaSsdTier& operator=(const QsaSsdTier&) = delete;

    // Active pinned prefill staging view of `lane`: one full layer history, 64-token pages and
    // identity table. Its planes hold the layer named by the last load_history call. Two buffers
    // per lane alternate so the next load does not wait for this buffer's H2D copy.
    [[nodiscard]] const PagedKVLayerView& staging_view(std::uint32_t lane) const;

    // Fill the lane's pinned staging with blocks [0, ceil(first_position / 4)) of (lane, layer),
    // reading each block from the hot pool when resident, else from the SSD file. Batched and
    // coalesced on the SSD side; waits only for the selected buffer's previous H2D copy.
    void load_history(std::uint32_t lane, std::uint32_t layer, std::uint32_t first_position);

    // Record that the host-to-device copy out of the lane's active pinned staging has been queued
    // on `stream`. A load waits only when it selects that buffer again, two layers later; the other
    // buffer can be filled while this copy and the current layer's GPU computation are in flight.
    void staging_copy_issued(std::uint32_t lane, cudaStream_t stream);

    // Wait pending work for (lane, layer), truncate its file and reset its hot map. The caller
    // must have synchronized the stream that may have written the layer's hot slots.
    void reset_layer(std::uint32_t lane, std::uint32_t layer);
    void reset_lane(std::uint32_t lane);

    // Publish a prefetch request for (lane, layer) from the device selection: launches the collect
    // kernel on `stream` and returns. `selected` is I32 [stride, tokens], `counts` I32 [tokens],
    // `first_device_word` points at the call's first position on the device.
    void request_prefetch(std::uint32_t lane, std::uint32_t layer, const Tensor& selected,
                          const Tensor& counts, const void* first_device_word,
                          std::int32_t tokens, cudaStream_t stream);
    // Block the calling host thread until the (lane, layer) prefetch has landed in the hot pool.
    void wait_prefetch(std::uint32_t lane, std::uint32_t layer);

    // Append BF16 K/V rows of `positions` into (lane, layer)'s hot pool (and queue completed
    // blocks for the SSD flush). `k`/`v` are contiguous BF16 [256, heads, tokens].
    // `map_only` tells the tier that no further kernel of this stream window reads the hot map
    // (wide prefill): after the append kernel retires, the flush writer may clear the layer's
    // busy window itself and flush concurrently. Narrow calls leave it false because resolve_hot
    // follows the append on the stream.
    void append(const Tensor& k, const Tensor& v, const Tensor& positions, std::uint32_t lane,
                std::uint32_t layer, cudaStream_t stream, bool map_only = false);

    // Extend the (lane, layer) kernel-exclusion window to the work queued on `stream` since
    // the append (e.g. kv_stream_resolve_hot reading the hot map): record the layer event after
    // those kernels so the host worker cannot touch the layer until they retire.
    void seal_stream(std::uint32_t lane, std::uint32_t layer, cudaStream_t stream);

    // The hot source for ops::kv_stream_resolve_hot.
    [[nodiscard]] KvStreamHotSource hot_source(std::uint32_t lane, std::uint32_t layer) const;

    // Raise if any GPU-side error or queue overflow was recorded by any layer.
    void check_errors();
    [[nodiscard]] Stats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::ops
