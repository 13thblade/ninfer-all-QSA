#pragma once

#include "core/arena.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "ninfer/ops/kv_stream.h"
#include "ninfer/ops/qsa_ssd_kv.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::models::qwen3_5 {

inline constexpr std::int32_t kKvInt8QuantGroup = 64;
inline constexpr std::int32_t kKvFp8QuantGroup  = 256;

// The QSA-27B block indexer state of one full-attention layer, one copy per concurrent
// sequence (lane) on rank 0: the sequence's pooled block keys by block, and the raw keys
// of the incomplete block before a call's first position. Each lane's planes are written
// only by the calls that run on that lane, so every lane's state coexists: a prefill that
// starts at position zero (a root request) repools its lane's planes from block zero and
// leaves the other lanes untouched, and a continuation's planes survive until a new
// sequence is admitted onto the same lane (and then belong to it).
struct QsaIndexerLayerState {
    Tensor pooled; // FP32 [indexer_head_dim, blocks]
    Tensor tail;   // FP32 [indexer_head_dim, compress_ratio - 1]
    // A speculative verification must not advance the live tail: the draft columns it
    // writes may be rejected, and the next append reads the pre-verification slots to
    // complete a block that straddles the call boundary. The verification pools into a
    // scratch copy and commit() replays only the accepted columns into `tail`.
    Tensor tail_scratch; // FP32 [indexer_head_dim, compress_ratio - 1]
    // Interleaved M-RoPE axis positions of the three tail slots, I32 [3, 3]
    // (slot, axis). An image/video prompt writes distinct t/h/w here; the next
    // call reads them when a completed block starts inside this tail. Text-only
    // calls write three equal axes, which is exactly the scalar rotation.
    Tensor tail_axes;
};

struct QsaStreamState;

// The indexer state of one concurrent sequence: one layer state per full-attention
// layer, in the compact layer order attn_mix receives.
struct QsaIndexerLaneState {
    std::vector<QsaIndexerLayerState> layers;
};

struct QsaIndexerState {
    std::uint32_t indexer_head_dim = 0;
    std::uint32_t compress_ratio   = 0;
    std::uint32_t blocks           = 0; // pooled slots: capacity / compress_ratio + 1
    std::uint32_t lanes            = 1; // concurrent sequences
    // The widest speculative verification, in columns. Zero without speculation. Each
    // (lane, layer) owns `record_width` columns of `records` at a fixed stride, so a
    // captured graph writes its projection at a stable address.
    std::uint32_t record_width = 0;
    // BF16 [query_rows + key_rows, lanes * layers * record_width], (lane, layer) blocks
    // in layer-major order: the verification's indexer projection of every column, kept
    // for commit() to replay the accepted prefix.
    Tensor records;
    // I32 [lanes]: the verification's first position, one word per lane, staged for the
    // same replay.
    Tensor first_position;
    // One per concurrent lane.
    std::vector<QsaIndexerLaneState> lane_states;
    // Non-owning: the Program's streamed-KV state, null when --kv-resident is
    // off. Hanging it off the indexer state lets run_qsa reach both without
    // threading a second pointer through every TextContext construction site.
    QsaStreamState* stream = nullptr;
};

// One segment of a lane's prefix for the streamed tier: a contiguous run of prefix
// blocks [first_block, first_block + count) whose host copy lives in one writer's
// per-sequence stream image (the index's per-node host_image, grouped at stage).
// The lane's prefix [0, resume_block) tiles by the segments in prompt order; the
// boundary block's tail columns are restored into the lane's own page at admission,
// so block resume_block and on read from the lane's own buffer.
struct QsaStreamPrefixSegment {
    std::uint32_t image       = 0; // stream image id (the backend slot the index binds)
    std::uint32_t first_block = 0;
    std::uint32_t count       = 0;
};

// --kv-resident under QSA: one streamed sparse-attention layer. `host` is the
// authoritative paged KV in pinned host memory (64-position pages, identity
// block table); `pool` is the device cache of 4-position pages whose block
// table is `map.table`. A narrow call resolves its selected blocks from host
// into pool and reads pool; a wide call reads the ordinary 64-position device
// layer instead and evicts the blocks it wrote.
struct QsaStreamLayerState {
    PagedKVLayerView host;
    PagedKVLayerView pool;
    ops::KvStreamMap map{};
};

struct QsaStreamState {
    std::uint32_t lanes  = 1;
    std::uint32_t layers = 0; // full-attention layers carrying a streamed copy
    std::uint32_t slots  = 0;
    std::uint32_t blocks = 0;
    std::uint32_t pages  = 0;
    std::uint32_t heads  = 0;
    std::uint32_t width  = 0;
    Tensor identity; // device I32 [pages], 0..pages-1, shared by every lane
    // One per (lane, layer), indexed lane * layers + layer.
    std::vector<QsaStreamLayerState> layer_states;
    // Streamed tier: the prefix [0, resume_block) of each lane, tiled by the writers'
    // stream images in prompt order (one entry per (image, first_block, count) run);
    // empty until a lane resumes over a prefix the read path picks its segments from.
    std::vector<std::vector<QsaStreamPrefixSegment>> lane_prefix;
    // The kernel-readable mirror of each lane's segments (one pinned buffer per lane,
    // holding KvStreamPrefixSegment records {base, first_block, count} the stream copy
    // kernel reads in place; the segment's base names the writer's stream image buffer).
    std::vector<std::unique_ptr<PinnedHostBuffer>> lane_prefix_tables;
    // Bytes of one streamed block record within a prefix source (the Host slab record).
    std::uint64_t record_stride = 0;
    // Per streamed layer, the offset of each plane within one block record (layer page
    // offset plus the plane's within-page offset); planes past the layout's count are
    // unused by the copy kernel.
    std::vector<std::array<std::uint64_t, 4>> layer_plane_offset;
    // The one remaining device text-KV layer, reused as a fully resident
    // 64-position staging copy shared by every QSA layer. `stage()` fills it
    // from that layer's pinned host copy before a wide call reads it.
    PagedKVLayerView staging;
    // Which (lane, layer) currently owns the staging bytes, and the position
    // frontier they cover. A narrow call appends to its host copy and
    // invalidates the cache (matching qwen4_exp's kv_staged / kv_staged_end).
    std::int32_t  staged_lane  = -1;
    std::int32_t  staged_layer = -1;
    std::uint32_t staged_end   = 0;
    // Per-lane tenure generation: the staging bytes were filled by one lane's tenure and may
    // only be reused by that same tenure (qwen4_exp's identity key names the LayerState that
    // filled the copy; the generation plays the same role here). hybrid_release_lane bumps it
    // on every release, and a fresh tenure's generation never equals the staged one.
    std::vector<std::uint64_t> lane_generation;
    std::uint64_t staged_generation = 0;
    // The SSD tier (--hostKV-resident): layers 1.. (L07 on) keep their authoritative KV in
    // per-(lane, layer) SSD files behind a pinned host hot pool; layer 0 (L03) keeps the
    // original pinned host copy. Null when the tier is off (every layer uses its host copy).
    ops::QsaSsdTier* ssd = nullptr;
    // Host pinned (layer 0, every lane) and device staging bytes, reported at startup.
    // ssd_bytes is the tier's pinned hot pools, maps, gather read slots and mailboxes.
    std::uint64_t host_bytes    = 0;
    std::uint64_t staging_bytes = 0;
    std::uint64_t ssd_bytes     = 0;
};

[[nodiscard]] inline bool qsa_stream_stage_stale(const QsaStreamState& stream, std::uint32_t lane,
                                                 std::int32_t layer,
                                                 std::uint32_t first_position) noexcept {
    return stream.staged_lane != static_cast<std::int32_t>(lane) ||
           stream.staged_layer != layer || stream.staged_end < first_position ||
           stream.staged_generation != stream.lane_generation[lane];
}

struct DecoderStateSpec {
    std::uint32_t full_attention_layers     = 0;
    std::uint32_t mtp_layers                = 0;
    std::uint32_t capacity                  = 0;
    std::int32_t kv_heads                   = 0;
    std::int32_t attention_head_dim         = 0;
    KvCacheStorage kv_storage                = KvCacheStorage::BFloat16;
    bool enable_mtp                         = false;
    std::int32_t kv_table_rows              = 1;
    std::uint32_t text_physical_page_groups = 0;
    std::uint32_t mtp_physical_page_groups  = 0;
    // The rank holding each full-attention layer's KV planes; empty puts every layer on rank 0.
    std::vector<std::size_t> text_layer_rank;
    // Tensor parallelism: how many of every full-attention layer's KV heads each rank holds, in
    // rank order (ranks [0, size) each hold a non-empty contiguous run). Empty keeps every head of
    // a layer on its `text_layer_rank` rank.
    std::vector<std::int32_t> text_kv_head_shares;
    // Position-split attention (--tensor-attention positions): every full-attention layer has
    // planes on ranks [0, size), each holding every KV head of the physical pages p with
    // p % size == its rank. Zero (or one) keeps the head shares or layer ranks above.
    std::uint32_t text_kv_position_ranks = 0;
    // Tensor parallelism dividing MTP's attention: how many of its KV heads each rank holds, as
    // `text_kv_head_shares`. Empty keeps the MTP cache whole on rank 0.
    std::vector<std::int32_t> mtp_kv_head_shares;
    // Invariant attention reductions over the text cache (--invariant-attention): its attention
    // calls split their keys into fixed segments for the capacity
    // (ops::causal_attention_invariant_segment_keys).
    bool invariant_attention = false;
};

struct PagedKVCacheLayout {
    DeviceKVPagePoolLayout pages;
    // One copy of the block tables per rank that runs attention layers of this cache.
    std::vector<KVExecutionTableLayout> execution_tables;
    std::uint32_t layers      = 0;
    std::uint32_t max_context = 0;
    std::int32_t kv_heads     = 0;
    std::int32_t head_dim     = 0;
    KvCacheStorage storage    = KvCacheStorage::BFloat16;
    // Tensor parallelism: each rank's KV heads of every layer; empty when one rank holds a layer.
    std::vector<std::int32_t> head_shares;
    // Position-split attention: the ranks whose planes divide every layer's pages; 0 otherwise.
    std::uint32_t position_ranks = 0;
    // Invariant attention reductions: the keys of one split, 0 for the tuned splits.
    std::uint32_t attention_segment_keys = 0;

    [[nodiscard]] std::size_t payload_bytes() const noexcept { return pages.payload_bytes(); }
};

class PagedKVCache;

class PagedKVCacheView {
public:
    PagedKVCacheView() noexcept = default;

    [[nodiscard]] bool valid() const noexcept { return cache_ != nullptr; }

    [[nodiscard]] std::uint32_t max_context() const noexcept;
    // `rank`: a tensor-parallel rank's heads of the layer; 0 otherwise.
    [[nodiscard]] PagedKVLayerView layer_view(std::uint32_t layer, std::size_t rank = 0) const;

private:
    friend class PagedKVCache;
    PagedKVCacheView(const PagedKVCache& cache, KVExecutionRowHandle row) noexcept;

    const PagedKVCache* cache_ = nullptr;
    // The row, not a tensor: each layer reads the copy of its row held by the layer's own rank.
    KVExecutionRowHandle row_;
};

class PagedKVCache {
public:
    // `backings[r]` is rank r's persistent device memory.
    PagedKVCache(std::span<const DeviceSpan> backings, const PagedKVCacheLayout& layout);
    // Every plane and table on rank 0.
    PagedKVCache(DeviceSpan backing, const PagedKVCacheLayout& layout);

    PagedKVCache(const PagedKVCache&)            = delete;
    PagedKVCache& operator=(const PagedKVCache&) = delete;
    PagedKVCache(PagedKVCache&&)                 = delete;
    PagedKVCache& operator=(PagedKVCache&&)      = delete;

    [[nodiscard]] std::uint32_t max_context() const noexcept { return max_context_; }

    [[nodiscard]] std::uint32_t layers() const noexcept { return layers_; }

    [[nodiscard]] DeviceKVPagePool& page_pool() noexcept { return pages_; }

    [[nodiscard]] const DeviceKVPagePool& page_pool() const noexcept { return pages_; }

    [[nodiscard]] KVExecutionTablePool& execution_tables() noexcept { return execution_tables_; }

    [[nodiscard]] const KVExecutionTablePool& execution_tables() const noexcept {
        return execution_tables_;
    }

    [[nodiscard]] PagedKVCacheView execution_view(const KVExecutionRowLease& row) const;

    // `rank`: a tensor-parallel rank's heads of the layer; 0 otherwise.
    [[nodiscard]] PagedKVBatchLayerView batch_layer_view(std::uint32_t layer,
                                                         std::size_t rank = 0) const;
    // The rank holding this layer's KV planes, which is also the rank whose block table it reads.
    // With tensor parallelism every rank in `head_shares()` holds some of them; this is rank 0.
    [[nodiscard]] std::size_t layer_rank(std::uint32_t layer) const;

    // Tensor parallelism: each rank's KV heads of every layer; empty otherwise.
    [[nodiscard]] std::span<const std::int32_t> head_shares() const noexcept {
        return head_shares_;
    }

    // Position-split attention: the ranks whose planes divide every layer's pages (each rank's
    // views give its page stride and residue); 0 otherwise.
    [[nodiscard]] std::uint32_t position_ranks() const noexcept { return position_ranks_; }

    // Invariant attention reductions: the keys of one split every attention call over this cache
    // takes (CausalAttentionExecutionEnvelope::invariant_segment_keys); 0 for the tuned splits.
    [[nodiscard]] std::uint32_t attention_segment_keys() const noexcept {
        return attention_segment_keys_;
    }

    [[nodiscard]] KvCacheStorage storage() const noexcept { return storage_; }

    // The ranks that hold KV heads of a layer.
    [[nodiscard]] std::size_t shares() const noexcept {
        return head_shares_.empty() ? 1U : head_shares_.size();
    }

    // A sealed cache: the edge store of layer l on the sth rank that holds heads of it at
    // [l * shares() + s], which batch_layer_view passes on.
    void bind_sealed_edges(std::vector<SealedKVEdges> edges);

private:
    friend class PagedKVCacheView;
    [[nodiscard]] PagedKVLayerView layer_view(std::uint32_t layer, const KVExecutionRowHandle* row,
                                              std::size_t rank) const;
    // A rank's plane of a layer: `kind` 0 K, 1 V, 2 K scales, 3 V scales.
    [[nodiscard]] std::size_t plane_index(std::uint32_t layer, std::size_t rank,
                                          std::size_t kind) const;

    DeviceKVPagePool pages_;
    KVExecutionTablePool execution_tables_;
    std::uint32_t layers_      = 0;
    std::uint32_t max_context_ = 0;
    std::int32_t kv_heads_     = 0;
    std::int32_t head_dim_     = 0;
    KvCacheStorage storage_    = KvCacheStorage::BFloat16;
    std::vector<std::int32_t> head_shares_;
    std::uint32_t position_ranks_         = 0;
    std::uint32_t attention_segment_keys_ = 0;
    std::vector<SealedKVEdges> sealed_edges_;
};

struct DecoderStateLayout {
    PagedKVCacheLayout text_kv;
    std::optional<PagedKVCacheLayout> mtp_kv;

    [[nodiscard]] std::size_t kv_payload_bytes() const noexcept;
};

[[nodiscard]] DecoderStateLayout plan_decoder_state(LayoutBuilder& builder,
                                                    const DecoderStateSpec& spec);
// One layout builder per rank: each layer's planes and each rank's block-table copy are laid out in
// that rank's own backing.
[[nodiscard]] DecoderStateLayout plan_decoder_state(std::span<LayoutBuilder* const> builders,
                                                    const DecoderStateSpec& spec);

struct DecoderState {
    PagedKVCache text_kv;
    std::optional<PagedKVCache> mtp_kv;

    DecoderState(std::span<const DeviceSpan> backings, const DecoderStateLayout& layout);
    DecoderState(DeviceSpan backing, const DecoderStateLayout& layout);

    [[nodiscard]] PagedKVCache* mtp_cache() noexcept;
    [[nodiscard]] const PagedKVCache* mtp_cache() const noexcept;
};

} // namespace ninfer::models::qwen3_5
