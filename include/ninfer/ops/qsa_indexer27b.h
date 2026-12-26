#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/qsa_budget.h"
#include "ninfer/ops/rope.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::qsa27b {

// Weights and positions for the Qwen3.8-27B QSA block indexer variant: FP32 pooled block keys,
// an optional pre-pooling key norm (`key_pre_norm`), variable selection width `top_blocks`, and
// optional interleaved 3-axis M-RoPE positions carried across calls by `tail_axes`.
// Distinct from ops::QsaIndexerWeights (Flash-Next's qsa_indexer) so both contracts coexist.
struct Weights {
    const Tensor* query_norm   = nullptr; // BF16 or FP32 [128]
    const Tensor* key_norm     = nullptr; // BF16 or FP32 [128]
    const Tensor* key_pre_norm = nullptr; // optional BF16 or FP32 [128] RMSNorm on each raw key before pooling
    bool unit_offset           = true;
};

// Interleaved 3-axis M-RoPE positions; all fields null selects scalar 1D positions.
struct Positions {
    // I32 [tokens, 3] axis-major layout (axis * stride + t), as ops::rope's M-RoPE positions.
    const Tensor* rope_positions = nullptr;
    // Persistent I32 [3, 3] (slot, axis) positions of the incomplete block's three tail slots
    // (layout axis * 3 + slot). Written by append before that append overwrites tail.
    Tensor* tail_axes = nullptr;
    // Optional 32 rotary-pair axis indices (0..2); null uses interleaved i % 3.
    const std::uint8_t* pair_axes = nullptr;
};

// Pools completed 4-token blocks into FP32 `pooled` [128, capacity] and leaves the incomplete
// block's keys in `tail` FP32 [128, 3]. A completed block is rotated at its first token's 3-axis
// position (read from `tail_axes` when that position precedes first_position). Supports YaRN
// factor and linear position interpolation with the model's shared frequency schedule.
void append(const Tensor& projection, const Tensor& first_position,
            const Weights& weights, float eps, const RopeYarn& yarn,
            Tensor& pooled, Tensor& tail, cudaStream_t stream, const Positions& positions = {});

[[nodiscard]] std::size_t select_workspace_bytes(std::int32_t tokens, std::int32_t capacity,
                                                 std::int32_t top_blocks = kQsaTopBlocksDefault);

// Selects up to `top_blocks` (1..kQsaTopBlocksMax) highest-scoring complete blocks per query into
// `selected` I32 [top_blocks, tokens] and their counts into `counts` I32 [tokens]; queries with
// fewer than top_blocks visible complete blocks select all of them. `top_blocks` must be fixed
// for the life of a captured graph. Run after append for the same tokens.
void select(const Tensor& projection, const Tensor& first_position,
            const Weights& weights, float eps, const RopeYarn& yarn,
            const Tensor& pooled, WorkspaceArena& workspace, Tensor& selected,
            Tensor& counts, cudaStream_t stream, const Positions& positions = {},
            std::int32_t top_blocks = kQsaTopBlocksDefault);

} // namespace ninfer::ops::qsa27b
