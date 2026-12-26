# Modifications

This repository is a fork of NInfer-all that adds support for **Qwen3.8-27B-QSA**
(Qwen3.8-27B with the QSA 4-token block-sparse attention branch grafted onto its 16
full-attention layers, with Qwen3.8 ViT and MTP kept working). This file records the changes
the fork carries relative to its upstream base, as section 4(b) of the Apache License 2.0
requires ("You must cause any modified files to carry prominent notices stating that You changed
the files"). It describes what differs in the current tree by module; the git history is the
authoritative record of individual commits.

## Fork base and attribution

| Item | Value |
| --- | --- |
| Upstream project | NInfer-all, https://github.com/iamwavecut/ninfer-all |
| Upstream copyright | The NInfer-all contributors (see CONTRIBUTORS.md) |
| Upstream commit | `f52abfe5bf7bf7d0b64abf6acf6941daceb8c399` (initial port on `5e6ea10d1f115dfaa3c00201f1df6e5cc463ab7d`, then merged with upstream `f52abfe5`) |
| Fork repository | https://github.com/13thblade/ninfer-all-QSA |
| License | Apache License 2.0, see LICENSE (unchanged from upstream) |
| Scope | 33 files added, 89 files modified relative to `f52abfe5` (counting this file as added); 0 files deleted |

The Qwen3.8-27B-QSA model weights and GGUF graft layout originate from higa2515
(https://huggingface.co/higa2515/Qwen3.8-27B-QSA-GGUF); the QSA llama.cpp port is by kuraneko1
(https://github.com/kuraneko1/Qwen3.8-27B-QSA-llama.cpp). The default long-16k (16K–1M context)
indexer asset comes from the Prefrontal-AI latent-sparse-attention line
(https://github.com/Prefrontal-AI/latent-sparse-attention); the older kuraneko1 v2 indexer asset
is still selectable explicitly at conversion time (`--indexer-asset legacy`).
The fork's additions and modifications are Copyright (c) 2026 13thblade, offered under the same
Apache-2.0 license.

## Changes by module

### `ops` — QSA-27B block indexer and budget limits

- Adds a dedicated operator contract in `include/ninfer/ops/qsa_indexer27b.h` and
  `src/ops/qsa_indexer/qsa_indexer27b.cu` (`ninfer::ops::qsa27b`), separate from upstream's
  `ops::qsa_indexer` (Flash-Next's QSA indexer files, kernels and tests are unchanged). It pools
  complete 4-token blocks into FP32 keys (`pooled` `[128, capacity]`), applies RMSNorm on query and
  key (with `DirectWeight` supporting BF16/FP32 norms and optional pre-pooling `key_pre_norm`),
  rotates with interleaved three-axis (t/h/w) M-RoPE plus YaRN / position interpolation using the
  trunk's frequency schedule (`Positions{rope_positions, tail_axes, pair_axes}`), keeps the
  incomplete block's raw keys in `tail` with their three positions in `tail_axes`, and scores
  `sum_h max(q_h · K_b, 0)` over complete blocks.
- `select` supports a variable block budget `top_blocks` in `1..kQsaTopBlocksMax` (65536) per query
  (`include/ninfer/ops/qsa_budget.h`: `kQsaTopBlocksDefault = 512`, `kQsaTopBlocksMax = 65536`).
  Queries with fewer visible complete blocks than `top_blocks` select all of them; `select` only
  writes `top_blocks` selected block columns and a `counts` column per query. `select` requires a
  fixed `top_blocks` for the life of a captured CUDA graph. `select_workspace_bytes` takes
  `top_blocks` (default 512).

### `ops` — `sparse_attention` variable budget and `kv_stream` streaming

- `include/ninfer/ops/sparse_attention.h` and `src/ops/sparse_attention/sparse_attention.cu` add a
  trailing `top_blocks` parameter (default `kQsaTopBlocksDefault` = 512) to
  `sparse_softmax_attention` and `sparse_softmax_attention_workspace_bytes`.
  - `top_blocks == 512` keeps upstream's exact routes: byte-attention fast path, tensor-core prompt
    path, split-attention kernel and the upstream `sparse_attention_merge_kernel` (so `qwen4_exp`
    and other default callers behave as upstream).
  - `top_blocks != 512` runs a generalized SIMT `sparse_attention_kernel` that strides `selected`
    by the runtime `top_blocks` and loops a runtime `splits = split_count(top_blocks)` number of
    position tiles, merged by `sparse_attention_merge_dynamic_kernel` (instantiated for 4, 6, 8,
    12, 16, 18 and 24 query heads; `sparse_attention_workspace_bytes` sizes the partial buffer
    for `split_count(top_blocks)`). Non-512 budgets work with paged 64-position pools and streamed
    4-position pools; sealed caches still require 512 blocks.
- `include/ninfer/ops/kv_stream.h` and `src/ops/kv_stream/kv_stream.cu` keep upstream's 7-argument
  `kv_stream_resolve` and ordinary map resolution untouched and add:
  - An 8-argument overload `kv_stream_resolve(..., pool, bool draft_columns, stream)` for
    partition-aware resolution (`resolve_partition_kernel`, used when a layer has a single owner
    and `map.copy_primary != nullptr`). When the selected union exceeds pool slots, the kernel
    protects column 0's shortlist (primary window) and writes, and degrades draft columns' blocks
    (equivalent to losing draft acceptance for that round) instead of failing the whole batch.
  - Interval `kv_stream_evict` overload, `kv_stream_minimum_slots`,
    `kv_stream_single_column_slots`, `kv_stream_degrade_verify_extents`, and partition diagnostics
    written unconditionally each round at `control[11..14]` (`need`, `placed`, `s_primary`, kept
    primary `min(placed, s_primary)`); upstream `control[10]` (`kLimitWord`) and `control[3]` are
    unchanged in meaning.
  - `src/models/qwen3_5/program/stream_fallback.h` holds non-`kv_only` stream overflow check and
    telemetry helpers (`check_qsa_stream_overflow` raises an `invalid_argument` naming the lane,
    pool slot count, layer demand and the `--kv-resident` lever; overflow/degraded round counts and
    max overflow code are surfaced through `SpeculativeStats` in `include/ninfer/observability/execution.h`,
    `include/ninfer/observability/resources.h` (`kv_stream_staging_bytes`, `kv_stream_host_pinned_bytes`),
    `src/runtime/contract/resources.h`, `src/serve/request_log.cpp` and `src/serve/generation_service.cpp`).
- `include/ninfer/ops/rope.h` and `src/ops/launcher/rope.cu` add an overload of
  `rope_yarn_frequencies(dim, pairs, theta, yarn, bool allow_interpolation)`: the original 4-argument
  entry point forwards with `false` (upstream behavior unchanged), while QSA's indexer passes
  `true` because it applies linear position interpolation itself per axis on shared frequencies.

### `models/qwen3_5` — config, loading, parameters and state images

- `src/models/qwen3_5/config.h` / `config.cpp` parse the QSA-27B branch config from the artifact
  (`config.text.qsa`, required by `--qwen38-27b-qsa`). `src/models/qwen3_5/load/text.cpp`,
  `load/bindings.h`, `load/prepare.cpp`, `weights.h`, `execution/parameters.h` and
  `execution/parameters.cpp` bind the QSA indexer weights and per-layer QSA mixer parameters
  (`QsaIndexerParameters` and attention block QSA config) into `TextContext`.
- `src/models/qwen3_5/state/decoder_state.h` defines:
  - `QsaIndexerLayerState` (`pooled`, `tail`, `tail_axes`, `tail_scratch`), `QsaIndexerLaneState`
    and `QsaIndexerState` (`lanes`, `layers`, `blocks`, `record_width`, `records` projection
    storage and `first_position` staging for verification replay, `stream` back-pointer to
    `QsaStreamState`, `lookahead_distance`).
  - `QsaStreamLayerState` (`host` pinned 64-position page view with identity block table, `pool`
    device 4-position page view with `map.table`, `ops::KvStreamMap map`) and `QsaStreamState`
    (`lanes`, `layers`, `slots`, `blocks`, `pages`, `heads`, `width`, shared `identity` table,
    shared device 64-position `staging` layer with `staged_lane`/`staged_layer`/`staged_end`,
    per-lane `lane_generation` tenure counters and cached staging frontier invalidation). The
    pinned host copy is authoritative for streamed history; `staging` is carrying/staging, not a
    second source of truth.
- `src/models/qwen3_5/state/state_image.h` / `state_image.cpp` carry the QSA indexer region
  (`pooled` block keys, `tail`, `tail_axes`) inside `StateImage` for QSA artifacts (layout geometry
  and host layout `qsa_pooled`). Segment copy helpers (`copy_to_host_segments` /
  `copy_from_host_segments`) gain trailing optional arguments (`include_qsa`, `qsa_stream`,
  `qsa_lane`) whose defaults preserve upstream non-QSA copy behavior. `src/models/qwen3_5/program/storage/session_snapshot.cpp`
  explicitly refuses persisting a session that owns `qsa_indexer_state` (clear `invalid_argument`
  instead of writing an incomplete snapshot).

### `models/qwen3_5` — execution (`text.cpp` / `attention.cpp` / lookahead)

- `src/models/qwen3_5/execution/text.cpp` (`run_qsa`, `qsa_indexer_append_select`,
  `qsa_lookahead_prepare`) implements Qwen3.8-27B QSA for both non-streamed and RAM-streamed
  execution, with QSA queries laid out over 4-token blocks and the trunk's 3-axis positions:
  - Prefill is dense causal attention over full layer KV by default (`--qsa-prefill` off); decode
    and verify always use `sparse_softmax_attention` over `qsa.block_budget` (or `--qsa-top-blocks`
    override). Indexer `append` runs on **every** prefill part unconditionally (even on dense
    prefill) so pooled keys exist for later sparse steps; `--qsa-prefill` switches prefill to
    sparse block attention.
  - Parts (`qsa_call_parts`) run per sequence lane with its own `QsaIndexerLaneState` and KV view
    (`sequence_lanes_`). For `branch` parts (`segment.state_destination_slot < 0`, e.g.
    `submit_branches`), indexer append writes into arena scratch `branch_tail`/`branch_axes` copied
    from the lane's persistent tail instead of mutating `state.tail`/`state.tail_axes`; lookahead
    preparation also passes `part.branch`.
  - Lookahead (`--qsa-lookahead`): `qsa_lookahead_prepare` is triggered after full-attention
    layers in `run_stage_layers` (`l-4` prepares the next full-attention layer; `l-8` prepares the
    full-attention layer `layer + 8` ahead, leaving the early layers such as L03/L07 to compute
    their own index in place). It projects index queries from an earlier hidden state, appends
    pools and runs `select` into one of two `qsa_lookahead_pending_` slots; when the target layer
    runs, `run_qsa` consumes `prepared_state->selected`/`counts` without repeating append/select
    and clears `target_full_index`. No environment variable overrides `qsa_prefill` or
    `qsa_lookahead_distance` (`NINFER_QSA_DENSE_PREFILL` and `NINFER_QSA_LOOKAHEAD` env hooks are
    not present).
  - MTP verify keeps each `(lane, layer)`'s indexer query/key projection rows in `qsa.records`;
    `src/models/qwen3_5/program/prefill.cpp` (`resolve_pending_raw` commit replay) replays only the
    accepted token prefix through `ops::qsa27b::append` on `tail_scratch` and advances persistent
    `tail`/`tail_axes` to the committed frontier. On QSA RAM-streamed admission,
    `qsa_reserve_materialization` also calls `commit_frontier(*text_address, reuse)` after mapping
    KV pages so a whole-prompt resume (`reuse == prompt_tokens`, zero suffix tokens) has a valid
    `committed_frontier` before any `trim_sequence_kv` runs, and initializes `RequestControl`'s
    `prompt_logprobs`/`prompt_records`/`prompt_scored` fields (via `QsaQuoteImpl.prompt_logprobs`).
  - RAM-streamed layer reads in `run_qsa`: wide prefill calls stage KV from the lane's pinned host
    planes into `staging` (skipping host refill only when `(lane, layer, lane_generation,
    staged_end)` already covers the range, and copying only the missing prefix) and evict device
    pool pages with interval `kv_stream_evict` after the pass; narrow decode/verify calls resolve
    through `kv_stream_resolve` (`draft_columns` = verification with drafts) from host planes into
    4-token pool pages and check partition overflow via `check_qsa_stream_overflow`.
- `src/models/qwen3_5/execution/attention.cpp` and `include/ninfer/observability` route the QSA
  attention branch and its stream statistics; `src/models/qwen3_5/program/graphs.cpp` and
  `src/models/qwen3_5/program/planning/startup.cpp` plan the additional QSA workspace and disable
  CUDA graphs whenever `qwen38_27b_qsa` runs with `max_concurrency > 1` (a captured graph bakes
  lane-specific state pointers and KV views, while a multi-lane replay is an arbitrary lane subset;
  `max_concurrency == 1` keeps graphs enabled).

### `models/qwen3_5` — program, prefix reuse and `qsa_store_`

- `src/models/qwen3_5/program/context.h`, `runtime_types.h`, `planning/request_plan.cpp`,
  `planning/startup.h` / `startup.cpp` and `program.h` add `ContextCacheMode::Qsa` plumbing into the
  Qwen3.5 `Program` (QSA admission quotes, reservations, lane prefix records and stream planning
  inputs). `qsa_stream_state` is created only when `inputs.qsa && context_cache.mode == Qsa`, with
  `plan.stream_slots` (4-token pages per lane's pool) derived from the resident window; startup
  rejects `stream_slots * 4 >= max_context` with an explicit error giving the `--kv-resident` window,
  the QSA pool floor (`floor_blocks * kKvStreamPageTokens`, i.e. `--qsa-top-blocks` plus verify
  columns) and `--max-context`. Both `startup` and `ProgramImpl` assert `mode`/`enabled`/
  `stream_slots`/`qsa_stream_state` consistency (`logic_error` backstop, never silent fallback).
- Non-streamed Hybrid support (`src/models/qwen3_5/program/prefill.cpp`,
  `src/models/qwen3_5/program/prefix/hybrid_program.cpp`, `hybrid_cache.h` / `hybrid_cache.cpp`):
  - Closes non-streamed gaps for QSA: `kv_only` passes are not used when `qsa_indexer_state` is
    present; `TextContext` also disables `kv_only_pieces` when `qsa_indexer_ != nullptr` and
    `effective_prefill_chunk` keeps `prompt_piece = 0` for QSA models so wide-chunk piece execution
    never splits QSA prefill layers; `in_pass_taps` is off for QSA (`prefill.cpp`) so Exact taps split prefill at
    `tap.position` and are captured at chunk boundaries by `hybrid_after_prefill_chunk`.
  - `HybridPrefixCache::start_snapshot_host_write` takes trailing `qsa_lane` (default sentinel
    `0xFFFFFFFF`) and copies the lane's QSA planes as part of the Host state image on a producer
    stream with a `qsa_done` event recorded before `done`, so `done` implies QSA bytes landed on
    Host (`PendingWrite` owns and recycles `qsa_done`).
  - QSA `Hybrid` `quote.fits` only selects snapshots whose Host replica is `CopyState::Resident`
    (because QSA snapshot indexer state comes from per-lane shared planes), and
    `reserve_materialization` sets `qsa_host_image` (`qsa_indexer_state.has_value()`) so restore
    always uses `image_restore` (Host image + QSA lane planes H2D on `restore_stream_` before the
    prelude event) and never falls back to a cross-lane `copy_slot` of shared QSA planes.
- RAM-streamed continuation tier (`src/models/qwen3_5/program/prefix/qsa_continuation.h` /
  `.cpp`, `qsa_continuation_program.cpp`, `qsa_image.h` / `.cpp`):
  - `qsa_quote` / `qsa_choose_reuse` compare three sources on the destination lane: lane `live`
    (`path_kind=0`, strict whole-held-key match) and lane prompt-end snapshot `anchor`
    (`path_kind=1`, whole-prompt match allowed), both checked against per-64-token-block media
    keys via `qsa_media_key_at`, and the global `QsaContinuationStore` (`path_kind=2` via
    `find_stored`). It also reports `lane_carries_foreign_state` so admission prefers a lane not
    holding another conversation's retained state. `qsa_prefix_reuse` only matches a held token
    key no longer than the prompt (strictly shorter for live keys, `<=` for whole-prompt keys).
  - `qsa_finish_lane` settles a consistent turn by retaining the lane's `live` state and prompt-end
    `snapshot` (plus MTP `retention.backend` draft address space) on the lane, releasing sequence
    text KV address space and retiring the continuation slot. `qsa_end_lane_tenure` bumps
    `lane_generation` and invalidates staging metadata on every tenure end.
  - `QsaContinuationStore` is a budgeted LRU store of Host pages (`kHostPageBytes = 8 MiB`,
    `kMinStoredTokens = 128`, never over-commits `host_budget`; `make_host_room` evicts LRU images
    when full). Only endpoint images (`path_kind = 0`) are written to it — on lane eviction
    (`qsa_drop_lane_retention(..., save_image=true)` → `qsa_store_lane_image`) or lane retire
    (`qsa_retire`) — so the cache holds each conversation's endpoint continuation with the QSA
    indexer region and its KV plane prefix, not a second full copy per turn closure.
  - Payload layout is `[StateImage with QSA region | lane host KV plane prefix chunks covering the
    key's whole 64-token pages | optional MTP backend KV pages]`. Both write and restore rebuild
    the chunk list at `key.position`, require `key.position == key.tokens.size()` and
    `stored.bytes == state_bytes + plane_bytes + backend_bytes`, and stream StateImage segments
    through `copy_to_host_segments` / `copy_from_host_segments` (`include_qsa=true`, `qsa_lane=lane`).
    Store write `device.synchronize()`s before host page packing; store restore `copy_from_host_segments`
    restores the new StateImage on compute streams, CPU-copies plane prefixes back into the lane's
    pinned host planes, invalidates lane staging and calls `kv_stream_reset` on every layer map of
    that lane so the next prefill refills device windows from the restored host planes.
  - `src/models/qwen3_5/program/storage/kv_store.h` `commit_frontier` / `destructive_truncate`
    handle `host_resident_` address spaces whose logical committed frontier exceeds the Device
    window pages (`frontier_past_window` keeps Device pages bounded by entitlement while the
    pinned host copy holds the full history).
  - Cleanup and failure recovery (`src/models/qwen3_5/program/transactions/commit.cpp`):
    `fail_all_cleanup` drops `qsa_lane_retention_` (`live`/`snapshot`/`backend` handles) and lane
    prefix records on every lane with `save_image=false` (failure cleanup never writes suspect
    state into the store) and ends each QSA tenure before `invalidate_lane`; `rebuild_context_stores`
    resets `qsa_lane_retention_` to empty after swapping in fresh stores so no stale handle from
    the old `state_store` can alias a slot in the new one, and ends tenures. Shutdown and OOM
    recovery leave zero unowned StateImages.
- `src/runtime/engine/context_cache/qsa_resource_manager.h` adds `QsaResourceManager` (a
  lane-count parameterized resource manager template instantiated over `ModelInstance::ModelContract`
  and wired in `src/runtime/engine/engine.cpp` alongside `engine_core.h` / `model_instance.cpp`).

### `runtime` — mode normalization, gates, capacity and option parsing

- `include/ninfer/engine_options.h` adds `ContextCacheMode::Qsa` to `ContextCacheMode`, and adds
  `EngineOptions` fields `qwen38_27b_qsa`, `qsa_top_blocks` (default 0 → artifact/default 512),
  `qsa_prefill` (default false) and `qsa_lookahead_distance` (default 0 = off; 4 = `l-4`, 8 = `l-8`).
- `src/runtime/engine/model_instance.cpp` (`normalize_engine_options`) enforces mode consistency:
  - QSA with `context_cache.enabled && mode == Legacy` throws; non-QSA with `mode == Qsa` (or QSA-only
    tuning fields `qsa_top_blocks != 0`, `qsa_prefill`, `qsa_lookahead_distance != 0`) throws.
  - With cache enabled: `mode == Qsa` requires positive `kv_resident_positions`; positive
    `kv_resident_positions` normalizes `mode` to `Qsa`; `mode == Hybrid` stays non-streamed.
  - With `context_cache.enabled == false` (`--no-prefix-reuse`): non-streamed root-only QSA is
    allowed only for non-`Qsa` mode and non-positive `kv_resident` (normalized to disabled marker
    `mode=Legacy, enabled=false` with `kv_resident_positions.reset()`); combining root-only with
    positive `kv_resident` or `mode=Qsa` throws explicitly.
  - QSA `max_concurrency` is capped at **32** (both explicit and automatic bounds; non-QSA keeps
    upstream's 1..64). `qsa_lookahead_distance` must be 0, 4 or 8; `qsa_top_blocks` must be `<= 65536`.
  - `--kv-host-mib` (upstream's host KV pool tier) is refused with `qwen38_27b_qsa` because the QSA
    stream stages through its own host copy and device staging layer. Multi-lane QSA with an explicit
    KV capacity that cannot fit every lane's window fails admission/startup planning with a specific
    message naming `--kv-resident`, `--qsa-top-blocks`, `--max-concurrency` levers instead of a generic
    OOM. Pinned host RAM allocation failures during startup report `pinned host RAM allocation
    failed (insufficient host RAM or pinning budget)` together with the requested byte count.
- `src/models/qwen3_5/program/planning/startup.cpp` backstops startup gates: QSA requires an
  artifact carrying the QSA indexer, runs on one device without tensor parallelism
  (`devices.size() == 1 && !tensor_parallel`), allows `max_concurrency <= 32`, allows only
  `SpeculativeBackend::None` or the model's own `Mtp` (DFlash/DFlash2/DSpark are not wired to QSA
  indexer), and refuses sealed KV cache formats. `src/product/qsa_top_blocks_options.h` provides
  `kQsaTopBlocksHelp`, `kQsaLookaheadHelp`, `parse_qsa_top_blocks_option` and
  `parse_qsa_lookahead_option` (accepting `off|l-4|l-8` and `0|4|8`). `src/product/kv_resident_options.h`
  updates `--kv-resident` help to document Qwen3.8-27B QSA RAM streaming windows. `src/runtime/engine/kv_capacity.cpp`,
  `prefill_pacing.h` and `src/models/qwen3_5/program/planning/output_budget.h` account for QSA
  state/window budgets in capacity and pacing curves.

### `serve`, `apps` — CLI / HTTP flag surface

- `src/serve/serve_options.h` / `serve_options.cpp`, `src/serve/generation_service.cpp`,
  `src/serve/operational_log.cpp`, `apps/cli/options.h` / `options.cpp` / `main.cpp` expose:
  - `--qwen38-27b-qsa` (QSA sparse branch on Qwen3.8-27B), `--qsa-top-blocks N` (1..65536; 0 keeps
    artifact/default 512), `--qsa-prefill` (sparse prefill; default dense prefill), and
    `--qsa-lookahead off|l-4|l-8` (also `0/4/8`; default `off`).
  - `--kv-resident N` semantics on Qwen3.8-27B QSA: `N > 0` selects RAM KV streaming
    (`ContextCacheMode::Qsa` with `context_cache.enabled=true`); `0`/`all` disables streaming
    (non-streamed Hybrid). `--no-prefix-reuse` gives non-streamed root-only QSA (`ninfer` single-shot
    CLI defaults to non-streamed root-only QSA unless `--kv-resident N>0` is given). Combining
    `--kv-resident N > 0` with `--no-prefix-reuse` is rejected at option parsing.
  - Legacy checkpoint-catalog cache selection is refused for QSA both directly
    (`--use-original-prefix-caching` raises `OptionConflict`, inheriting from `invalid_argument`)
    and through flags that implicitly select Legacy (`legacy_cache_flag` handling: non-streamed
    and streamed QSA reject `--host-state-slots`, `--context-cache-policy` etc.; RAM-streamed QSA
    only permits `--device-state-slots` with a value `>= concurrency`, while Hybrid applies its
    own slot checks). QSA with `--use-original-prefix-caching` is also rejected at startup.
  - `apps/perplexity/main.cpp` adds QSA flags and supports non-streamed QSA scoring
    (`--qwen38-27b-qsa`, `--qsa-top-blocks`, `--qsa-prefill`, `--qsa-lookahead`, `--kv-resident 0`),
    and explicitly raises `OptionConflict` at startup for `--qwen38-27b-qsa --kv-resident N > 0`
    because `ProgramImpl::causal_score` forbids `context_cache.enabled`. (RAM-stream perplexity can
    be evaluated with a Generation `Engine` using `prompt_logprobs`; see tests below.)
  - `ninfer-serve` startup operational logs report QSA history window (artifact's vs overridden),
    CUDA graph policy, streamed KV staging / MTP pool / pinned host KV sizes and store budgets.
- Upstream non-QSA default `EngineOptions` behavior is unchanged: for non-QSA models
  `context_cache.mode` remains `Legacy` enabled by default, `max_concurrency` stays 1..64, native
  dense attention is untouched, `kDefaultMediaLiveBytes` stays upstream's 2 GiB, vision token limits
  stay `vision_tokens = options.max_context`, and image cold-prefix RoPE uses upstream's `rope_delta`.

### `tools/convert`, `scripts` — conversion and indexer assets

- `tools/convert/convert_qsa27b.py` is the one-command QSA conversion/graft entry point: converts a
  Qwen3.8-27B GGUF (or QSA GGUF donor via `--donor` / `QSA_INDEXER_GGUF`) and grafts the QSA block
  indexer when the GGUF lacks it. It packs the indexed proposal head by default, and offers
  `--indexer-asset default|legacy|<path>` to select the bundled long-16k asset manifest
  (`tools/convert/assets/indexer_tensors-long-16k-1M-heavy.manifest.json`, default), the legacy
  kuraneko1 v2 manifest (`indexer_tensors.manifest.json`), or an explicit asset directory; the
  asset manifest schema is validated (`has_indexer_asset` / `indexer_asset_path` in `qsa_gguf.py`).
- `tools/convert/qsa_gguf.py` implements QSA GGUF tensor mapping/grafting for Qwen3.8-27B;
  `tools/convert/qsa_graft_recipe.py` builds the graft recipe; `tools/convert/quasar_nvfp4_qsa.py`
  extends QUASAR NVFP4 conversion to QSA (`quasar_nvfp4.py` refactors its argument parser into
  `conversion_parser(..., with_dflash2=...)` so QSA conversion can share flags while upstream QUASAR
  behavior stays the default). `tools/convert/qwen3_5.py`, `gguf_blocks.py` and `__main__.py` wire
  QSA blocks/assets into the converter CLI and tensor readers. `tools/convert/extract_indexer_tensors.py`
  and `extract_long_16k_indexer.py` extract FP32+BF16 indexer tensors from donors / training
  checkpoints into the asset safetensors + JSON manifests. `scripts/verify_qsa_gguf.py` verifies
  converted QSA GGUF artifacts.
- `tools/bench/pcie_bandwidth_monitor.py`, `tools/bench/run_qsa27b_32k_ab.py` and
  `tools/bench/run_qsa27b_kvstream_bench.py` are PCIe/KV-stream benchmark helpers carried for
  local measurements (not part of engine runtime).

### Tests

- Added C++ tests: `tests/ops/test_qsa_indexer27b.cpp` (indexer append/select vs FP64 oracle across
  geometries, budgets and positions), `tests/models/qwen3_5/test_qsa_continuation_store.cpp`
  (`QsaContinuationStore` page budgeting, LRU eviction, exact key and `whole` rules),
  `tests/models/qwen3_5/test_qsa_lane_prefix.cpp` (lane prefix record/tenure and reuse-choice logic),
  `tests/models/qwen3_5/test_qsa_stream_fallback.cpp` (stream overflow/verify-degrade helpers), and
  `tests/models/qwen3_5/test_qsa_paths_real.cpp` (real-artifact scenarios selected by
  `NINFER_QSA_REAL_SCENARIO` and `NINFER_QSA_LOOKAHEAD`: `chunk`, `hybrid-taps`, `stream-store`,
  `stream-cleanup` shutdown leak regression, `stream-whole-resume` whole-prompt frontier regression,
  `branches-hybrid`, `branches-stream`; plus explicit-only driver scenarios `stream-ppl` and
  `stream-diag-prefill` used for RAM-stream PPL and diagnostic measurement, not in `all`).
  Registered in `tests/ops/tests.cmake` and `tests/models/qwen3_5/tests.cmake`.
- Extended existing tests: `tests/ops/test_sparse_attention.cpp` (non-512 budgets 256, 1024, 65536,
  gated calls passing `top`, streamed 4-token pools and QSA-27B group-6 geometries), `tests/ops/test_kv_stream.cpp`
  (partition resolve diagnostics `control[11..14]`, verify degradation helpers), `tests/models/qwen3_5/test_state_image_layout.cpp`
  (QSA layout fields), `test_runtime_mechanisms.cpp`, `tests/test_context_cache_defaults.cpp` (QSA
  mode/Legacy/root-only/concurrency 32/lookahead/CausalScoring normalization gates), `test_cli_options.cpp`,
  `test_serve_options.cpp`, `test_kv_capacity.cpp` and `test_prefill_pacing.cpp`. Upstream
  `tests/ops/test_qsa_indexer.cpp` (Flash-Next indexer) is unchanged.
- `tests/models/qwen3_5/test_engine_hybrid_prefix_real.cpp` only adds diagnostic failure printing
  and explicit sequential `Engine` release in scenarios that otherwise hold two 27B weight sets in
  24 GiB of VRAM (plus an env-controlled read-count debug knob); `exercise_restore_exact` and
  `hybrid_options` are unchanged from upstream.
- Added Python tests `tests/convert/test_qwen3_8_27b_qsa_gguf.py`, `test_qsa_graft.py`,
  `test_indexer_asset.py` and `test_long_16k_asset.py` (the last requires an external `.pt` training
  checkpoint and skips cleanly when absent).

### Documentation

- Updates `docs/cli.md`, `docs/options.md`, `docs/server-options.md`, `docs/serving.md`,
  `docs/weight-conversion.md` and `docs/context-cache.md` to describe the QSA flags, `--kv-resident`
  RAM streaming vs non-streamed Hybrid vs root-only modes, conversion with `--indexer-asset` and
  known limits. `README.md` keeps the fork-specific QSA header unchanged and updates its copied
  upstream section to upstream `f52abfe5`'s README; `README.md` and `MODIFICATIONS.md` are the two
  files carrying the fork's Apache-2.0 change notice.

## Not carried here

Relative to the earlier fork branch (`qsa-lookahead`, `223dfe009`), this branch intentionally does
**not** carry the following, by design:

- **SSD KV offload**: no `ops/qsa_ssd_kv` sources, no `--hostKV-resident` or `--kv-ssd-dir` flags, no
  SSD stream warning or SSD-specific fields; the only KV tier below device KV is the RAM-streamed
  pinned host KV with the Host `qsa_store_` prefix image store.
- **Legacy checkpoint-catalog QSA reuse**: refused with explicit errors and CLI bypass blocks.
  Non-streamed reuse runs on `ContextCacheMode::Hybrid` and RAM-streamed reuse runs on
  `ContextCacheMode::Qsa` (`qsa_lane_prefix` + `qsa_store_`).
- **Fork media / vision-token limits and RoPE patches**: the fork's 12 GiB `kDefaultMediaLiveBytes`
  default, its media token cap changes, and its `rope_axes.h` image-RoPE patch are not carried;
  upstream `f52abfe5`'s 2 GiB media budget, `vision_tokens = options.max_context` and `rope_delta`
  handling are used (QSA indexer 3-axis positions read upstream position arrays).
- **Fork GDN BF16 control donor override**: the earlier `NINFER_GDN_CONTROLS_BF16` environment
  override is not part of this converter; conversion uses upstream's tensor storage paths.
- **Fork NVFP4 W4A16 wide-tile schedule edits**: upstream `f52abfe5`'s linear/fused projection
  schedules are unchanged (`src/ops/linear` and fused SwiGLU/attention-input schedules have no
  fork diff).
- **Historical merge chronicle**: old `MODIFICATIONS.md` upstream-merge log sections and old base
  metadata (`9ba127602` / `ded3a4a7`) are replaced by this single ledger against `f52abfe5`
  (the port was first built on `5e6ea10d` and then merged forward to `f52abfe5` in git history).

## Known limits

- Requires an artifact carrying QSA indexer tensors (`config.text.qsa`); `--qwen38-27b-qsa` on a
  non-QSA artifact is refused. QSA flags (`qsa_top_blocks`, `qsa_prefill`, `qsa_lookahead`) on a
  non-QSA `EngineOptions` are refused.
- Single GPU only: no multi-device or tensor parallelism (`--devices` multi-card / `--tensor-parallel`
  rejected). `--kv-host-mib` (upstream's generic host KV pool tier) cannot be combined with QSA;
  sealed KV cache formats are not supported by the QSA branch.
- Speculative decoding is limited to `none` or the model's own `mtp` (`--spec mtp`); DFlash,
  DFlash2, DSpark, DSpine and ngram-only drafters are not wired to the QSA indexer (`--ngram-draft-tokens 0`
  is recommended when isolating MTP performance). `qwen3_5` QSA with `--max-concurrency > 1` runs
  without CUDA graphs; `max_concurrency` is capped at **32** (`33` refused explicitly).
- RAM streaming geometry: `--kv-resident` pool floor (`--qsa-top-blocks` plus verify columns, times
  4 positions per block/page) must stay strictly below `--max-context` on every lane; otherwise
  startup fails with an explicit error rather than silently disabling streaming or reducing window.
  Streamed `kv_stream` pools that overflow a column-0 shortlist raise an explicit error naming the
  lane and `--kv-resident` lever; draft-column overflow degrades draft columns (counted in
  `qsa_stream_degraded_rounds` telemetry).
- `qsa_store_` is a volatile Host RAM LRU store (no SSD/disk persistence). Restart-time `qsa_store_`
  persistence and QSA `session_snapshot` save/restore are not supported (`session_snapshot`
  explicitly throws for QSA indexer state). `qsa_prefix_reuse` requires exact token-key match of the
  stored/held key at its own length: a prompt shorter than a lane's held live key does not resume
  from that live key (it falls back to another source or root prefill).
- `ninfer-perplexity` supports non-streamed QSA scoring only (`--kv-resident 0` or omitted); its
  causal scoring program forbids prefix caches, so `--qwen38-27b-qsa --kv-resident N > 0` is
  rejected explicitly at startup (`OptionConflict`). RAM-streamed PPL is supported through a
  Generation `Engine` with `EngineOptions.prompt_logprobs` (exercised by `stream-ppl`).
- `--qsa-lookahead` (`l-4`, `l-8`) is approximate and off by default: it trades a small sparse-prefill
  PPL increase and lower indexer capture (in 64K diagnostics: capture ~0.965 off → ~0.935 `l-4` →
  ~0.905 `l-8`) for earlier selection overlap; it is not a free throughput win in every workload.

## Selected files

### Added (`A`, relative to `f52abfe5`)

- `MODIFICATIONS.md`
- `include/ninfer/ops/qsa_budget.h`
- `include/ninfer/ops/qsa_indexer27b.h`
- `scripts/verify_qsa_gguf.py`
- `src/models/qwen3_5/program/prefix/qsa_continuation.cpp`
- `src/models/qwen3_5/program/prefix/qsa_continuation.h`
- `src/models/qwen3_5/program/prefix/qsa_continuation_program.cpp`
- `src/models/qwen3_5/program/prefix/qsa_image.cpp`
- `src/models/qwen3_5/program/prefix/qsa_image.h`
- `src/models/qwen3_5/program/stream_fallback.h`
- `src/ops/qsa_indexer/qsa_indexer27b.cu`
- `src/product/qsa_top_blocks_options.h`
- `src/runtime/engine/context_cache/qsa_resource_manager.h`
- `tests/convert/test_indexer_asset.py`
- `tests/convert/test_long_16k_asset.py`
- `tests/convert/test_qsa_graft.py`
- `tests/convert/test_qwen3_8_27b_qsa_gguf.py`
- `tests/models/qwen3_5/test_qsa_continuation_store.cpp`
- `tests/models/qwen3_5/test_qsa_lane_prefix.cpp`
- `tests/models/qwen3_5/test_qsa_paths_real.cpp`
- `tests/models/qwen3_5/test_qsa_stream_fallback.cpp`
- `tests/ops/test_qsa_indexer27b.cpp`
- `tools/bench/pcie_bandwidth_monitor.py`
- `tools/bench/run_qsa27b_32k_ab.py`
- `tools/bench/run_qsa27b_kvstream_bench.py`
- `tools/convert/assets/indexer_tensors-long-16k-1M-heavy.manifest.json`
- `tools/convert/assets/indexer_tensors.manifest.json`
- `tools/convert/convert_qsa27b.py`
- `tools/convert/extract_indexer_tensors.py`
- `tools/convert/extract_long_16k_indexer.py`
- `tools/convert/qsa_gguf.py`
- `tools/convert/qsa_graft_recipe.py`
- `tools/convert/quasar_nvfp4_qsa.py`

### Modified (`M`, relative to `f52abfe5`)

- `README.md`
- `apps/cli/main.cpp`
- `apps/cli/options.cpp`
- `apps/cli/options.h`
- `apps/perplexity/main.cpp`
- `cmake/NinferTargets.cmake`
- `docs/cli.md`
- `docs/context-cache.md`
- `docs/options.md`
- `docs/server-options.md`
- `docs/serving.md`
- `docs/weight-conversion.md`
- `include/ninfer/engine_options.h`
- `include/ninfer/observability/execution.h`
- `include/ninfer/observability/resources.h`
- `include/ninfer/ops/kv_stream.h`
- `include/ninfer/ops/rope.h`
- `include/ninfer/ops/sparse_attention.h`
- `src/models/qwen3_5/config.cpp`
- `src/models/qwen3_5/config.h`
- `src/models/qwen3_5/execution/attention.cpp`
- `src/models/qwen3_5/execution/parameters.cpp`
- `src/models/qwen3_5/execution/parameters.h`
- `src/models/qwen3_5/execution/text.cpp`
- `src/models/qwen3_5/execution/text.h`
- `src/models/qwen3_5/load/bindings.h`
- `src/models/qwen3_5/load/prepare.cpp`
- `src/models/qwen3_5/load/text.cpp`
- `src/models/qwen3_5/program/context.h`
- `src/models/qwen3_5/program/decode.cpp`
- `src/models/qwen3_5/program/graphs.cpp`
- `src/models/qwen3_5/program/planning/output_budget.h`
- `src/models/qwen3_5/program/planning/request_plan.cpp`
- `src/models/qwen3_5/program/planning/startup.cpp`
- `src/models/qwen3_5/program/planning/startup.h`
- `src/models/qwen3_5/program/prefill.cpp`
- `src/models/qwen3_5/program/prefix/hybrid_cache.cpp`
- `src/models/qwen3_5/program/prefix/hybrid_cache.h`
- `src/models/qwen3_5/program/prefix/hybrid_program.cpp`
- `src/models/qwen3_5/program/program.cpp`
- `src/models/qwen3_5/program/program.h`
- `src/models/qwen3_5/program/program_impl.cpp`
- `src/models/qwen3_5/program/program_impl.h`
- `src/models/qwen3_5/program/runtime_types.h`
- `src/models/qwen3_5/program/speculative/mtp.cpp`
- `src/models/qwen3_5/program/speculative/target_verification.cpp`
- `src/models/qwen3_5/program/storage/context.cpp`
- `src/models/qwen3_5/program/storage/kv_store.h`
- `src/models/qwen3_5/program/storage/session_snapshot.cpp`
- `src/models/qwen3_5/program/transactions/commit.cpp`
- `src/models/qwen3_5/program/transactions/materialization.cpp`
- `src/models/qwen3_5/program_sources.cmake`
- `src/models/qwen3_5/state/decoder_state.h`
- `src/models/qwen3_5/state/state_image.cpp`
- `src/models/qwen3_5/state/state_image.h`
- `src/models/qwen3_5/weights.h`
- `src/ops/basic_sources.cmake`
- `src/ops/kv_stream/kv_stream.cu`
- `src/ops/launcher/rope.cu`
- `src/ops/sparse_attention/sparse_attention.cu`
- `src/product/kv_resident_options.h`
- `src/runtime/contract/resources.h`
- `src/runtime/engine/engine.cpp`
- `src/runtime/engine/engine_core.h`
- `src/runtime/engine/kv_capacity.cpp`
- `src/runtime/engine/model_instance.cpp`
- `src/runtime/engine/prefill_pacing.h`
- `src/serve/generation_service.cpp`
- `src/serve/generation_service.h`
- `src/serve/operational_log.cpp`
- `src/serve/request_log.cpp`
- `src/serve/serve_options.cpp`
- `src/serve/serve_options.h`
- `tests/models/qwen3_5/test_engine_hybrid_prefix_real.cpp`
- `tests/models/qwen3_5/test_runtime_mechanisms.cpp`
- `tests/models/qwen3_5/test_state_image_layout.cpp`
- `tests/models/qwen3_5/tests.cmake`
- `tests/ops/test_kv_stream.cpp`
- `tests/ops/test_sparse_attention.cpp`
- `tests/ops/tests.cmake`
- `tests/test_cli_options.cpp`
- `tests/test_context_cache_defaults.cpp`
- `tests/test_kv_capacity.cpp`
- `tests/test_prefill_pacing.cpp`
- `tests/test_serve_options.cpp`
- `tools/convert/__main__.py`
- `tools/convert/gguf_blocks.py`
- `tools/convert/quasar_nvfp4.py`
- `tools/convert/qwen3_5.py`

### Deleted (`D`, relative to `f52abfe5`)

- (none)
