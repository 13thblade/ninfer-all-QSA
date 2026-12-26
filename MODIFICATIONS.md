# Modifications

This repository is a fork of NInfer-all that adds support for
**Qwen3.8-27B-QSA**. This file records the changes the fork carries relative to
upstream, as section 4(b) of the Apache License 2.0 requires ("You must cause any
modified files to carry prominent notices stating that You changed the files").
It is a record of what differs, by module; the git history remains the
authoritative record.

## Fork base and attribution

| Item | Value |
| --- | --- |
| Upstream project | NInfer-all, https://github.com/iamwavecut/ninfer-all |
| Upstream copyright | The NInfer-all contributors (see CONTRIBUTORS.md) |
| Upstream commit | `9ba127602` (merged after `5fe310779`) |
| Fork repository | https://github.com/13thblade/ninfer-all-QSA |
| License | Apache License 2.0, see LICENSE (unchanged from upstream) |
| Scope | 36 files added, 97 modified relative to the tracked upstream commit; no upstream file deleted |

The model weights and GGUF conversion are by higa2515
(https://huggingface.co/higa2515/Qwen3.8-27B-QSA-GGUF); the QSA llama.cpp port
is by kuraneko1 (https://github.com/kuraneko1/Qwen3.8-27B-QSA-llama.cpp).
The fork's additions and modifications are Copyright (c) 2026 13thblade,
offered under the same Apache-2.0 license.

## Changes by module

### NVFP4 W4A16 fused prefill

The fused SwiGLU, attention input and residual-add projections select dedicated
MMA tiles at 512, 1024, 2048 and 4096 tokens. The GDN input projection selects
its wide tile at 1024, 2048 and 4096 tokens. These schedules apply on every GPU
that runs the corresponding W4A16 path and use its existing BF16 operands, FP32
accumulation and fused outputs.

On a QUASAR Qwen3.8-27B prompt of 4162 tokens, the combined schedules improved
median paired prefill throughput by 10.91% (512) and 9.88% (1024) on an unlocked
RTX 3090 Ti. On the same card at stock tensor throughput, the corresponding gains
were 1.57% and 0.00%. At 1024, two of six stock pairs were 0.76% slower and four
tied at the CLI's reporting precision. Measurements cover one GPU model.

On streamed QSA with the QUASAR NVFP4 weights, BF16 KV and 4096 resident
positions, the same-card unlocked comparison at 16,404 prompt tokens gave
1620 to 1750 tok/s for chunk 2048 and 1650 to 1800 tok/s for chunk 4096
(three runs per schedule and width). The larger tiles use the existing
MMA instantiations. The chunk workspace was 295 MiB and 585 MiB respectively.
At 65,556 tokens, the median of two requests reached 1255 tok/s at chunk 1024,
1405 at 2048 and 1500 at 4096. With the previous schedule at the same 4096
width the median was 1400 tok/s.

### `ops` — QSA sparse attention and the block indexer

- `src/ops/qsa_indexer/qsa_indexer.cu` scores the block indexer: keys pooled
  through a pre-key RMSNorm (`key_pre_norm`), interleaved three-axis (t/h/w)
  M-RoPE positions with YaRN and position interpolation, and per-lane indexer
  state so one program can score several sequences.
- The indexer's three norm weights (`query_norm`, `key_norm` and the fork's
  `key_pre_norm`) are read through upstream's `DirectWeight`, so they arrive as
  BF16 or FP32 exactly as the artifact stores them; the two projections stay
  BF16. `unit_offset` in `QsaIndexerWeights` distinguishes a multiplicative gamma
  from the zero-centred `1 + w` form, and all three readers honour it —
  `norm_rope_row`, `pre_norm_key` and `qsa_score_kernel` alike.
- `src/ops/sparse_attention/sparse_attention.cu` selects and attends with the
  model's 24-over-4 geometry. The selection budget is a call argument
  (`include/ninfer/ops/qsa_budget.h` holds the shared cap and geometry), and the
  split count, merge bound and partial-softmax workspace are derived from that
  call's budget (`split_count(top_blocks)`). QSA-27B runs the six-head group on SIMT.
  Flash-Next's twelve-head group follows the upstream master tensor-core dispatch
  for wide calls. The FP64 oracle tests both groups with distinct 1024-block selections.
- `src/ops/launcher/rope.cu` launches the interleaved three-axis rotation the
  indexer and the text attention share under QSA.

### `models/qwen3_5` — the QSA executor

- `--qwen38-27b-qsa` selects the sparse branch of every full-attention layer.
  `execution/text.cpp` (`run_qsa`) splits a call into one part per sequence lane
  — the rows of a decode/verify batch, the segments of a batched prefill, or the
  whole single-sequence call — and each part scores, appends and reads through
  its own lane's indexer state, row-bound KV view and stream pool. A
  verification stages its indexer projection in a persistent per-(lane, layer)
  record plane and its tail in a scratch copy, so commit() can replay only the
  accepted prefix.
- A prefill that already holds its layer's complete KV routes to the read-only
  dense causal attention (`causal_softmax_attention_cached`) instead of scoring
  and gathering a selection it has already copied; decode and speculative
  verification keep the sparse route, whose pool holds only the resolved blocks.
  `NINFER_QSA_DENSE_PREFILL=0` restores the sparse selection for both.
  The route itself is gated on the phase, not on that choice: no prefill chunk
  reads the `--kv-resident` decode pool, so a dense prefill needs no special
  guard against the pool's narrow-T path.
- `--vision` is enabled under QSA: the indexer takes the prompt's 3-D M-RoPE
  positions, and a multimodal prefill runs the dense route.
- The artifact's own MTP drafts drive speculative decoding under QSA; only the
  MTP backend is wired to the indexer.
- `config.*`, `execution/parameters.*`, `load/text.cpp` and `weights.h` bind the
  indexer's configuration and weights, including the 80 `blk.N.indexer.*` tensors
  a QSA GGUF carries (F32 in the source GGUF; the converter casts them to BF16,
  the format the kernels read).
- `program/planning/startup.cpp` sizes the selected matrix, the indexer and split
  workspaces, and the streamed-KV pool from the same selection budget, reserves
  the dense operator's transient capacity beside the sparse one, and admits up
  to the engine's eight concurrent lanes. Under streamed KV it lays out one
  indexer plane plus one tail-axis plane per (lane, layer), an MTP-only record
  plane and first-position word, one device stream pool and map per (lane,
  layer), the shared staging layer, and the pinned host planes. Each pool
  follows its own axis: the single text layer holds one lane's history
  (`--max-context`, not the lane-count sum) because prefill is serialized and
  stages one lane at a time; the MTP pool holds one dense history per lane plus
  its draft window; the stream pools hold `--kv-resident` pages per (lane,
  layer); the indexer planes hold `--max-context / compress_ratio` block keys
  per (lane, layer), the qwen4_exp pooled-slots rule.
- A prefix-append prefill keeps the prompt's `rope_delta` in `io_.rope_delta` and
  rotates its continuation at `token index + rope_delta`, so a cached media prompt
  resumes at the same absolute M-RoPE position as a cold prefill of the whole
  prompt. `execution/rope_axes.h` holds the axis-count rule; `execution/text.cpp`
  applies it to new queries, new K/V rows and the first generated token.

### `state` — per-lane QSA state and the state image

- `state/decoder_state.h` carries one indexer lane state per lane (pooled block
  keys, live tail, tail M-RoPE axes, verification scratch) and the Program's
  streamed-KV state: a `host`, `pool` and residency-map triple per (lane, layer),
  the pinned host planes that hold the authoritative KV, and the shared staging
  layer with its identity table. A lane's tenure bumps the staging generation, so
  the next tenant cannot read bytes it did not write.
- `state/state_image.*` adds the QSA payload to the state image. The host image
  carries every layer's pooled keys, live tail and tail axes in one fixed order;
  the device layout binds one such plane set per lane and moves the "rest" part
  through the lane's planes. A state image without the QSA region, or without its
  Host replica, cannot restore a QSA lane; the admission falls back to a
  shallower source instead of resuming from stale planes.
- `program/storage/session_snapshot.cpp` and `program/transactions/commit.cpp`
  use those gates: under the Legacy catalog a QSA session is refused rather than
  saved without its indexer state, the QSA region is trusted only in its Host
  slab, an endpoint image lands it in the destination lane's planes, and a resume
  from a prefix is accepted only on the lane that still owns that state (owner and
  generation checked on commit).

### `program/prefix` — the streamed tier's continuation store and resume

- `program/prefix/qsa_continuation.h` holds the small pieces the recording, the
  store and the admission share: `HeldPrefix` (tokens, cumulative media key,
  position), `LanePrefixRecord` (the lane's `held` and `anchor` prefixes, the
  sequence's own per-64-token media keys, and the lane epoch), `qsa_prefix_reuse`
  (upstream's strict-prefix rule), `qsa_media_key_at` / `qsa_vision_key_at`,
  `qsa_reuse_trace` (`NINFER_DEBUG_REUSE`), the parametric image layout
  (`QsaImageGeometry`, `qsa_image_bytes`, `qsa_copy_image`,
  `qsa_kv_bytes_per_head_token` — the KV width follows `--kv-dtype`, never a
  hardcoded 1,024 bytes) and the plane chunk copy.
- `program/prefix/qsa_continuation.cpp` implements the layout arithmetic and
  `QsaContinuationStore`: 8 MiB page-aligned host pages, exact-key images, a
  budget with LRU eviction, a 128-token floor, longest-prefix lookup keyed at each
  image's own length, prefix dropping, and payload write/read. There is no disk
  tier.
- `program/prefix/qsa_image.*` maps a lane's authoritative KV to image order:
  each plane contributes the `ceil(position / 64)` whole host pages its key
  reached. Page is the outermost contiguous axis of `[leading, 128, heads,
  pages]` (`ne[0]` is the inner one), so the prefix is a byte prefix of the plane:
  one memcpy per plane, no strided gather and no staging buffer.
  `qsa_collect_plane_prefix_chunks` derives the chunks from the image key, save
  uses the held position and restore uses `stored.key.position`; admission
  requires `state + plane + backend` to equal the payload exactly for that key.
- `program/prefix/qsa_continuation_program.cpp` is the admission itself:
  `qsa_quote` settles the three-way choice (the lane's live prefix, its
  prompt-end snapshot, the store's longest image); `qsa_reserve` starts the
  sequence, adopts the lane's live state or snapshot when one continues the
  prompt, or lands an image — its StateImage half, which now carries the QSA
  indexer region (so a store resume restores pooled/tail/tail_axes, not just GDN
  and hidden), through `copy_from_host_segments`, its text-KV planes through
  `qsa_copy_image`, and its MTP backend-KV pages through
  `DeviceKVPagePool::copy_from_host` (restoring `mtp_kv_valid` and the committed
  frontier, then letting the bridge advance it as a live resume does);
  a store landing also resets every streamed layer's `KvStreamMap` for that lane
  and drops the shared staging triple, so decode cannot trust residency entries
  left behind by the tenant that was evicted from the lane;
  `qsa_retire` writes an endpoint image before the lane is released and charges
  the real StateImage geometry, so a store failure never fails the request that
  just finished. Anchor capture runs where a prompt ends (`prefill.cpp`) and also
  saves the lane's indexer tail and tail-axes, so a same-lane turn-closure resume
  restores them and the boundary block pools from the prompt's partial keys
  instead of the endpoint's stale tail (the reuse point stays at the anchor so the
  running GDN/hidden snapshot stays position-consistent). The lane's record is
  advanced in `program_impl.cpp` where the KV frontier moves.
- `program/prefix/hybrid_program.cpp` is upstream except for the pieces that are
  not reuse: the loud refusal to build the hybrid cache for the streamed tier,
  the two QSA StateImage gates (a snapshot's QSA state is only restorable from its
  Host replica), and `qsa_end_lane_tenure` / `qsa_clear_lane_prefix` in
  `hybrid_release_lane` (which therefore runs with or without a hybrid cache).
  `hybrid_host_layout.*`, `hybrid_persist.*` and
  `runtime/prefix_cache/prefix_index.*` are upstream verbatim again; the streamed
  tier no longer reuses blocks through the hybrid cache's Host slab.
  `hybrid_cache.*` carries one fork change beyond upstream: the snapshot capture
  and restore thread the owning sequence's `qsa_lane` through
  `copy_to_host_segments` / `copy_from_host_segments`, so a device-resident QSA
  snapshot is captured from, and landed into, the lane that actually ran it
  instead of always lane 0 (which under concurrency would poison the shared
  snapshot with the wrong lane's indexer).
- `program/planning/request_plan.cpp` binds a request to a lane: it reports the
  three-way scan under `NINFER_DEBUG_REUSE`, keeps the Legacy catalog's lane
  ownership rule, and lets the streamed tier choose its lane in the resource
  manager. The program plumbing carries the admission types
  (`QsaAdmissionQuote`, the pending publication, the lane-selection helpers) in
  `program.h`, `program_impl.*`, `program.cpp`, `context.h`, `decode.cpp`,
  `graphs.cpp`, `prefill.cpp`, `runtime_types.h` and `program_sources.cmake`.

### `runtime` — cache mode, admission and capacity

- `runtime/engine/context_cache/qsa_resource_manager.h` presents the same
  ResourceManager surface as `HybridResourceManager`, so scheduling, prefill,
  decode and commit orchestration stay shared. Its quote is taken against every
  free lane and the highest reuse wins; a tie goes to a lane that carries no
  other conversation's state, so serial root admissions spread over lanes instead
  of stacking on lane 0 and evicting its state. A reservation completes
  synchronously (the image's two halves are host memory), progress publishes the
  sequence it already started, and terminal settlement retires the lane's prefix
  into the store before the lane is released.
- `runtime/engine/engine.cpp` selects that core for `ContextCacheMode::Qsa`.
- `runtime/engine/model_instance.cpp` normalizes the mode: it rejects Legacy
  policies and shared/long-anchor catalogs, sizes the private catalog and the
  state-image pool for the lanes (two images per lane: the sequence in flight and
  its prompt-end snapshot), turns `--host-cache-mib auto` into "no store" (roots
  only), and refuses an explicit `--max-context` that cannot hold every lane with
  a hint that names `--kv-resident`. The Legacy-catalog normalization for a QSA
  branch built through the Engine API still keeps exactly one conversation.
- `runtime/engine/kv_capacity.cpp` accepts the host-resident curve's zero byte
  stride and caps the resolved page count at the curve's maximum.

### `ops/kv_stream` — streamed KV

- `--kv-resident N|all|auto` (`src/product/kv_resident_options.h`) sets how many
  positions of each sparse-attention layer's KV stay in device memory; past them
  the layers stream from pinned host memory. `all` and the literal `0` both resolve
  to the fully-resident sentinel (zero streamed positions); under
  `--qwen38-27b-qsa` that selects the device-resident Hybrid path rather than the
  streamed tier, while a positive `N` streams. `auto` follows the upstream preset
  (all with device experts, 32,768 with host or disk experts).
- `src/ops/kv_stream/kv_stream.cu` and `include/ninfer/ops/kv_stream.h` move the
  authoritative KV to pinned host memory behind one shared staging layer and plan
  the device pool at two windows, column 0 plus one column of draft headroom
  (`2 * --qsa-top-blocks` blocks, 4096 tokens at the default 512;
  `planning/startup.cpp`). The query-block count is budget-parametric
  (`kKvStreamQueryBlocks`, `kv_stream_minimum_slots(tokens, query_blocks)`), and a
  committed call without draft columns refuses an overflowing pool (control[3] 2)
  instead of emptying a real column's shortlist. The pool's CLOCK sweep runs two
  passes: it first takes slots nothing reads this round, and only then reclaims a
  draft column's slot, which costs that column its KV and is reported as the
  recoverable overflow.
- Prefill and the device pool are disjoint: `run_qsa` takes the narrow pool route
  only for `phase != Phase::Prefill` calls that fit the stream window, so every
  prefill chunk reads the shared staging layer regardless of `--qsa-prefill`.
  The route lives inside the QSA-only executor; a run without
  `--qwen38-27b-qsa` keeps its native dense attention and never reaches it.
- An overflowing round degrades on the device, before acceptance:
  `resolve_kernel` writes the worst overflow code into a per-lane device flag and
  empties the draft columns' shortlists (their blocks are `-1` in the table),
  `kv_stream_degrade_verify_extents()` then withholds those lanes' drafts so the
  acceptance kernel itself licenses column 0's target token with consistent
  lengths, anchors and selected hidden state. `program/stream_fallback.h` folds
  the per-lane words for the code-2 refusal and the K/V-only pass gate; a
  streamed QSA layer never runs the last-layer K/V-only fast path, whose device
  text-KV index has only the shared staging layer. `request_done.speculative`
  reports `qsa_stream_overflow_rounds`, `qsa_stream_degraded_rounds` and
  `qsa_stream_max_overflow_code`.

### `serve`, `apps/cli` — the flag surface

- `--qwen38-27b-qsa` is accepted by `ninfer-serve`, `ninfer` and
  `ninfer-perplexity`, and `--qsa-top-blocks N` by the same three, through the
  shared `src/product/qsa_top_blocks_options.h`. The count is in four-token
  blocks, 1 to 65,536; unset or `0` keeps the artifact's own 512 blocks, and the
  value is fixed at startup so a captured graph replays the grid it captured.
- `--qsa-prefill` (`ninfer-serve` only) sends prefill through the sparse branch
  as well; under `--kv-resident` every prefill chunk — dense or sparse — reads
  the shared staging copy of the layer and never the decode pool, and restoring
  a store image invalidates the lane's residency maps at admission; it is
  refused without
  `--qwen38-27b-qsa`, and `resolved_qsa_prefill()`
  (`program/planning/startup.cpp`) resolves it ahead of the legacy
  `NINFER_QSA_DENSE_PREFILL=0` spelling. Dense prefill stays the default
  and uses the complete staged layer.
- `src/serve/serve_options.cpp` selects `ContextCacheMode::Qsa` only when
  `--qwen38-27b-qsa` runs with a **positive** `--kv-resident`; `all` and `0` (both
  resolved to the fully-resident sentinel) fall through to the shared
  `ContextCacheMode::Hybrid` device-resident path, so a non-streamed QSA run keeps
  the hybrid content-addressed block tree and its per-frontier snapshots.
  `--host-cache-mib` is the store's budget. It refuses `--qwen38-27b-qsa` with
  `--use-original-prefix-caching`, because the checkpoint catalog has no
  candidate that could rebuild a QSA session.
- `src/serve/operational_log.cpp` logs the effective history window with the
  source it came from; `src/serve/request_log.cpp` carries the stream counters.
- Vision follows `--max-context`: `frontend/frontend.cpp` drops the 32,768-token
  aggregate ceiling (`include/ninfer/base.h` raises the media accounting ceiling
  to 12 GiB), and `generation_service.cpp` sizes the per-request host patch buffer
  from `--max-request-mib`. Device footprint is unchanged: the per-item bound
  still sizes the workspace.

### `tools/convert` — the converter and the weight graft

- `qsa_gguf.py` implements the `qwen3_8_27b_qsa_gguf` recipe registered in
  `gguf_blocks.py`; it teaches the converter the 80 extra `blk.N.indexer.*`
  tensors, and `convert_qsa27b.py` is the one-shot wrapper that writes a single
  `.ninfer` artifact. The converter un-folds the norms' `1 + w` offset and casts
  the donor's F32 indexer projections to BF16; the three indexer norms follow
  `text_config.fp32_direct`, which keeps them FP32 — a straight passthrough of the
  GGUF's own F32 values, 24 KiB for the whole model — instead of rounding them.
  Every other direct norm and the GDN convolution stay BF16, because the fused
  `gdn_norm_gating_proj`, `gdn_input_proj` and `rmsnorm_rope` kernels reject FP32
  operands. Its parser (`build_parser`) pins the default that packs the indexed
  proposal head, with an explicit opt-out.
- `qsa_graft_recipe.py` grafts the indexer. The shared GGUF converter uses native BF16
  GDN controls when the whole donor matches the stored BF16 words or Q8_0 bytes,
  including scales. A missing or incompatible GDN donor silently selects the GGUF controls.
  The indexer and GDN extraction scripts write manifests under `tools/convert/assets/`.
  Both routes resolve the indexer norms' direct format through
  `qsa_gguf.indexer_direct_format(config)`, so a graft carries the same FP32 norms
  as an artifact converted straight from a QSA GGUF.
- `extract_long_16k_indexer.py` reads the pooled-key QSA indexer out of
  Prefrontal-AI's long-16k-1M-heavy distillation checkpoint
  (https://github.com/Prefrontal-AI/latent-sparse-attention) into
  `assets/indexer_tensors-long-16k-1M-heavy.{safetensors,manifest.json}`: sixteen
  layers of `index_qk_proj` split into query and key rows, the two zero-centred
  Gemma norms stored verbatim (`norm_form=zero-centred`), and the donor's
  model-level YaRN-40 rotation recorded as provenance (`distillation_rope`) rather
  than as a setting — the engine rotates the indexer with the trunk's own plan.
  That donor has no per-token key norm, so a graft from it registers four roles
  and the Op takes its pool-then-norm path. It is the converter's default indexer
  asset: the legacy kuraneko1 v2 asset is read only when named
  (`--indexer-asset legacy` or `NINFER_QSA_INDEXER_ASSET=legacy`), and a missing
  default stops the conversion with a request for the raw `.pt` donor rather than
  downgrading to different weights.
- The indexer's `key_pre_norm` is optional end to end (`Bindings::optional_direct`,
  `std::optional<WeightId>`, `std::optional<Tensor>`); its absence is what selects
  the Op's pool-then-norm path, so no configuration flag can disagree with the
  tensors an artifact actually carries.
- `scripts/verify_qsa_gguf.py` is the offline preflight for a downloaded QSA GGUF.

### `models/qwen3_5` — QSA lookahead selection

- `NINFER_QSA_LOOKAHEAD=1` (also `l-4`) prepares the next full-attention layer's
  indexer at the preceding full-attention layer, using the target layer's input
  normalization on that earlier residual. `NINFER_QSA_LOOKAHEAD=l-8` uses the
  residual from two full-attention layers earlier. Consecutive targets have
  independent pending selection buffers, so preparing L19 does not overwrite L15.
  L03 has no prepared source and always computes its own selection in place.
- L03 and L07 always have a host-resident option with the ordinary streamed path.
  L03 is the only full host copy for off/l-4; l-8 additionally keeps L07 resident
  and starts SSD offload at L11. The same layer-count rule drives host-plane
  allocation and memory accounting: all layers without SSD, one layer for off/l-4
  and two layers for l-8. The shared staging validity check covers lane, layer,
  tenure generation and covered position, and narrow calls invalidate it.
- The SSD prefetch mailbox has one request per lane, capped at 32 concurrent
  requests. Each SSD layer can hold one pending request while another is being
  collected. Pool reservation runs on the device before the host wait, while the
  hot copy remains ordered after the prefetch and the current append.

### `ops/qsa_ssd_kv` — SSD-backed KV offload

- `QsaSsdTier` keeps authoritative BF16 K/V in one append-only file per
  (lane, layer), fronted by a pinned host hot pool. Records contain all K/V heads
  of a four-token block, so SSD runs match the QSA indexer block exactly. A SIEVE
  map tracks hot slots, dirty generations, flush state and the frontier. Lane
  reset waits for pending I/O and truncates both map and file; failed resets
  quarantine the lane until admission retries successfully.
- Reader workers deduplicate claims, acquire slots with a deadline, sort batched
  requests by file and offset, and publish errors instead of leaving a mailbox
  stuck. Read and write queues cancel and drain failed io_uring operations before
  releasing caller buffers. `NINFER_QSA_SSD_READERS` remains an optional diagnostic
  override; increasing it is not assumed to help every workload.
- Prefill uses bounded pinned read slots and a GPU gather kernel instead of a
  full-layer host staging copy. Each chunk of at most 64 MiB is prepared and then
  gathered before its slot is reused, which keeps long-context reads correct
  without allocating a full session of host KV. Hot slots and read slots stay
  pinned until their gather event retires. A dedicated history loader prepares
  the next full-attention layer while the main CUDA stream gathers the current
  one, with explicit Preparing/Ready/Gathering ownership.
- Wide and narrow append paths both allocate and update metadata per four-token
  block rather than per token. The wide path splits map update, parallel K/V copy
  and finalization. Finalization uses a block-wide prefix sum to write flush ring
  entries in parallel while preserving block order, generation and overflow
  behavior. Host memory accounting includes maps, hot pools, gather slots,
  mailboxes and wide-append state.
- `tests/ops/test_qsa_ssd_kv.cpp` independently checks collect results, narrow
  and wide append state, flush entries, K/V bytes and gather results over hot and
  SSD sources. Coverage includes narrow/wide boundaries, rejected-draft rewrites,
  non-aligned 257-block appends, and a 64 MiB-plus gather that would overwrite an
  unchunked read slot. CPU-oracle, racecheck and synccheck runs are clean.

### Tests

- Operator: `tests/ops/test_qsa_indexer.cpp` covers the 24-over-4 select, the
  three-axis M-RoPE with YaRN and interpolation, and the selection budget;
  `test_sparse_attention.cpp` and `test_kv_stream.cpp` cover the attention and
  streaming paths. Its FP32 arms run both weight forms against the FP64 oracle —
  a multiplicative gamma (`unit_offset=false`) and the zero-centred `1 + w` the
  27B stores — so the combination the engine actually executes is covered.
- Streamed tier: `tests/models/qwen3_5/test_qsa_lane_prefix.cpp` pins the lane
  record (frontier follows writes, a stop cut truncates, the media key is the
  record's own, a text-only prefix keys zero, the anchor catches a prompt that
  drops the generation, clear drops everything);
  `test_qsa_continuation_store.cpp` covers the prefix rule, budget and LRU order,
  exact-key refresh, the 128-token floor, page alignment, longest prefix lookup,
  the KV-width table across precisions, image arithmetic at 13,312 / 67,136 /
  131,072 tokens, the plane and payload round trips with the short-payload
  refusal, and the three-way choice (live, anchor, store, an equal-length
  regenerate, a media mismatch, and a lane epoch change that leaves only the
  store). Its length-model checks pin the per-plane page prefix at aligned and
  unaligned keys (128 vs 129 tokens), the image total against the geometry
  model byte for byte, a store round trip that restores the prefix without
  writing any page past the key, an absent plane being skipped and an
  out-of-capacity key clamping to the whole plane.
- State and layout: `tests/models/qwen3_5/test_state_image_layout.cpp` covers the
  QSA regions of the image; `tests/models/qwen3_5/test_engine_hybrid_prefix_real.cpp`
  gates its readout/shared-read diagnostics behind `NINFER_TEST_READOUT_DEBUG` and
  `NINFER_TEST_SHARED_READS`, and serializes the reference engine in the
  stop-string scenario so one 27B model fits a 24 GiB card.
- Options: `tests/test_cli_options.cpp` and `tests/test_serve_options.cpp` cover
  the flags and the cache-mode selection; `test_kv_capacity.cpp` and
  `test_context_cache_defaults.cpp` cover the capacity policy; and
  `test_prefix_cache_index.cpp` is upstream's again.
- Positions: `tests/models/qwen3_5/test_prefill_rope_axes.cpp` pins the axis
  count of cold, prefix-append and multimodal prefills, and the post-media
  `index + rope_delta` equivalence a prefix-append prefill relies on.
- Overflow fallback: `tests/models/qwen3_5/test_qsa_stream_fallback.cpp` covers
  the per-lane overflow words, the streamed K/V-only gate and the device-side
  degradation rules; `tests/ops/test_kv_stream.cpp` pins the two-column pool
  floor, column 0's residency, the truncated draft shortlists and the round
  flag, plus the reset contract: a populated map loses every block and slot and
  the next resolve re-fetches them from the replaced host pages;
  `tests/test_prefill_pacing.cpp` covers the QSA step floor.
- Converter: `tests/convert/test_qwen3_8_27b_qsa_gguf.py` and
  `test_gguf_blocks.py`.

### Build

- `cmake/NinferTargets.cmake` stages the FFmpeg/curl runtime closure next to
  every binary. The vcpkg zlib port outputs `zlib.dll`, so the closure glob
  matches `zlib*.dll`; the previous `z.dll` name matched nothing and the staged
  binaries aborted at load time with an unresolved `zlib.dll` import.
- `src/models/qwen3_5/program_sources.cmake` adds the store, image and admission
  sources; `tests/models/qwen3_5/tests.cmake` registers their tests.
- `.github/workflows/windows-release-cuda13.yml` builds the CUDA 13.4.3 Windows
  release on hosted runners: it configures the five architectures, shards the
  compile eight ways through `build-object-shard.py` (whose `windows` weight table
  keeps the two-hour units apart), and replays the graph against a restored ccache
  to link and package. Its dispatch inputs narrow a run to one `shard`, set the
  compile `jobs` per shard (default 1) and `split_compile` (`off` disables it,
  because CMake reads `0` as "use every core"), and it prints the runner's free
  memory around the compile; `build-object-shard.py` retries a failed batch once,
  which is what the 16 GiB runners need when `cicc` dies mid-batch.

### Benchmarks and diagnostics

- `tools/bench/pcie_bandwidth_monitor.py` samples
  `nvmlDeviceGetPcieThroughput` through `ctypes` from a background thread and
  integrates the readings over request windows; the engine carries no PCIe
  counters of its own.
- `tools/bench/run_qsa27b_kvstream_bench.py` (`perf32k`, `pcie512k`) and
  `run_qsa27b_32k_ab.py` drive a server through those windows.
- `NINFER_DEBUG_REUSE` prints `[resume]` (per-lane live/anchored/stored and the
  chosen path), `[admit]` (the lane and the reuse a request actually took) and
  `[retire]` (the image written). `SpeculativeStats`
  (`include/ninfer/observability/execution.h`) carries the three
  `qsa_stream_*` counters, `observability/resources.h` reports the staging and
  pinned-host KV bytes beside the MTP pool, and the KV-frontier diagnostic in
  `program/storage/kv_store.h` names the frontier, the committed frontier and the
  page capacity when a commit is rejected.

### Documentation

- `README.md` states the fork's attribution, the four flags, the streamed-KV
  floor and the QSA prefill/decode measurements.
- `docs/cli.md` and `docs/serving.md` list `--qwen38-27b-qsa`,
  `--qsa-top-blocks`, the Qwen3.8-27B reading of `--kv-resident` and the media
  accounting ceiling; `docs/cli.md` also carries `--qsa-prefill` with its legacy
  environment spelling; `docs/maintainer/qwen4-exp-model.md` records where the sparse
  branch sits in the Qwen4 experimental model, and that this fork makes its width
  runtime-selectable.

### Not carried here

An earlier experimental line of work — no longer on any branch, the streamed
tier having overtaken it — kept a conversation's resume state inside the hybrid
cache, with snapshot ownership marks, live-lane prefix pages and block-level Host
slabs. That line is not part of this branch: the pieces it had put into
`hybrid_cache.*`, `hybrid_host_layout.*`, `hybrid_persist.*` and `prefix_index.*`
were reverted, because the streamed tier's block content lives in the pinned host
planes while the hybrid cache's Host layout describes dense Device pages that
under `--kv-resident` are bookkeeping placeholders carrying no KV, so a slab
copied from them restores nothing. The streamed tier resumes through its own
store instead (above), and the hybrid cache refuses to be built for it.

## Known limits

- A store resume now carries the MTP draft KV (the image's backend-KV region), so a
  drafting request resumes from a stored endpoint image just as from a live or
  anchor state; the earlier "store refused while MTP drafts run" guard is gone.
- A turn-closure (anchor) resume under MTP rebuilds its draft KV from a fresh
  backend plus the bridge, so the reused prompt prefix's draft KV is not carried
  and that request's MTP accept rate is lower than a live resume's; output stays
  correct (target verification). Reusing the retained draft KV here is a deliberate
  non-optimization: the path is rare (a regenerate or a reply-dropping branch, not
  a normal follow-up), and the fix would reopen the committed-frontier accounting.
- `--host-cache-mib auto` has no streamed-tier model yet: without an explicit
  budget the store stays absent and the tier admits roots only. The default
  budget is 8 GiB; `--host-cache-mib 0` disables the store.
- Only a conversation's endpoint is written to the store. A turn closure resumes
  from the lane's retained prompt-end snapshot instead; an image is what a
  conversation resumes from once another session took its lane. An image carries
  only the key's whole host pages per plane, so its cost follows the retained
  length rather than the lane's full `--max-context` plane capacity.
- QSA runs on one device without tensor parallelism, with at most the engine's
  eight lanes, and with CUDA graphs off above one concurrent request. Upstream
  `qwen4_exp` (native QSA) also runs batches of several sequences eagerly, so a
  per-row lane indirection inside captured kernels has no upstream
  implementation to follow.
- `--qwen38-27b-qsa` cannot be combined with `--use-original-prefix-caching`: the
  checkpoint catalog is upstream-shaped and carries no QSA state. Built through
  the Engine API, a QSA Legacy branch is still restricted to one conversation's
  own next turn.
- Streaming needs the context to be larger than the pool floor (`2 *
  --qsa-top-blocks` blocks, or `--kv-resident` when that is larger); a context at
  or below it turns streaming off and keeps every full-attention layer resident
  (the startup warning names the levers).
- The upstream context-store options do not apply to the QSA streamed tier:
  `--prefix-cache-file` (and the other hybrid-only flags) are refused at startup
  with a family-specific error. The QSA store is selected by a positive
  `--kv-resident` and its own `--host-cache-mib` budget, not by the hybrid tier's
  cache file.

### Upstream merge of 22 November 2026

The tracked upstream base moved from `87c35b6d4` to `8f029b0ca` (77 commits:
Inkling 2, quantized KV planes including `mxfp8`, a context store with
checkpoints and a disk tier, and GGUF MMQ work). 226 upstream files and 124 fork
files changed, 29 in both; only three text conflicts, none in the QSA core.
`docs/cli.md` and `docs/serving.md` keep the fork's QSA flag rows and take
upstream's superset `--kv-dtype` / `--spec` rows. `src/serve/operational_log.cpp`
keeps the QSA history-window and pinned-host-KV lines alongside upstream's
`own_cache` family branch; Qwen3.8-27B is not in that branch, so it still logs
through the hybrid/context-cache lines. Upstream's new `--prefix-cache-file`
option path assigned a null `catalog_option` into a `std::string` on the QSA
tier and crashed at startup; `src/serve/serve_options.cpp` now substitutes an
empty string (and `"the default"` in the conflict message) so the existing
`refuse_family_options` guard rejects it with a clear error instead.

### Upstream merge of 23 November 2026

The tracked base moved from `8f029b0ca` to `baef81615` (21 commits: Flint and
Gemma 4 thinking budgets, Inkling 2 long-context and DSpark performance, a
`POST /shutdown` admin route behind `--admin-token`, and engine checkpoint
fixes). 40 upstream files and 124 fork files changed, 8 in both; a real merge
had zero text conflicts and touched no QSA-core file. The one overlapping hunk
was the README changelog line, where the automatic merge kept both the fork's
QSA rows and upstream's new entries. `generation_service.cpp` auto-merged: the
fork's `catalog_cache_flag` null fix and the QSA refusal branch are intact;
upstream only removed Gemma4/Flint's `--default-thinking-budget` refusal.

Build note: this merge changed seven headers (`serve_options.h` gained
`admin_token`, `http_server.h` gained `shutdown_handler_`, and five others).
With MSVC + Ninja under a Chinese locale, `/showIncludes` can leave a TU's
dependency record empty, so an incremental build reused objects compiled
against the old struct layouts. The result was startup corruption — a garbage
`SamplingOverrides::top_p` (`top_p must be in [0,1]` during warmup) and, after
touching only part of the graph, an access violation while moving
`ServeOptions` into the model registry. Building with `VSLANG=1033` after
touching every header/TU that mentions `ServeOptions`, `ModelDefinition`, or
the sampling structures produced a clean binary: all six suites, gateA
(`ANCHOR_MATCH=True`, `kind=2 cached=750`), the logprobs probe (8/8 tokens,
cold -0.015738 / resumed -0.013672) and longrun (14/14 at `prefill=33`) match
the pre-merge numbers. No source change was needed; the merge is exactly the
two parents' tree.

### Upstream merge of 26 November 2026

Merge `f4ae417a5` brings in the 10 commits from `5fe310779` through
`9ba127602`. Inkling 2 gains MXFP8 expert banks with host and disk residency.
Its DFlash2 drafter can verify a whole draft block when the draft count is
omitted. Git automatically merged changes to `README.md`,
`docs/weight-conversion.md` and `tests/test_cli_options.cpp`.
The fork continues to use SIMT for QSA-27B's six-head sparse attention and
the wide W4A16 schedules for fused prefill.

## Selected files

### Added

Root (1)

- `MODIFICATIONS.md`

.github/workflows (1)

- `.github/workflows/windows-release-cuda13.yml`

docs/maintainer (1)

- `docs/maintainer/qsa-vlsa-graft-plan.md`

include/ninfer/ops (1)

- `include/ninfer/ops/qsa_budget.h`

scripts (1)

- `scripts/verify_qsa_gguf.py`

src/models/qwen3_5/execution (1)

- `src/models/qwen3_5/execution/rope_axes.h`

src/models/qwen3_5/program (1)

- `src/models/qwen3_5/program/stream_fallback.h`

src/models/qwen3_5/program/prefix (5)

- `src/models/qwen3_5/program/prefix/qsa_continuation.cpp`
- `src/models/qwen3_5/program/prefix/qsa_continuation.h`
- `src/models/qwen3_5/program/prefix/qsa_continuation_program.cpp`
- `src/models/qwen3_5/program/prefix/qsa_image.cpp`
- `src/models/qwen3_5/program/prefix/qsa_image.h`

src/product (1)

- `src/product/qsa_top_blocks_options.h`

src/runtime/engine/context_cache (1)

- `src/runtime/engine/context_cache/qsa_resource_manager.h`

tests/convert (3)

- `tests/convert/test_indexer_asset.py`
- `tests/convert/test_long_16k_asset.py`
- `tests/convert/test_qwen3_8_27b_qsa_gguf.py`

tests/models/qwen3_5 (4)

- `tests/models/qwen3_5/test_prefill_rope_axes.cpp`
- `tests/models/qwen3_5/test_qsa_continuation_store.cpp`
- `tests/models/qwen3_5/test_qsa_lane_prefix.cpp`
- `tests/models/qwen3_5/test_qsa_stream_fallback.cpp`

tools/bench (3)

- `tools/bench/pcie_bandwidth_monitor.py`
- `tools/bench/run_qsa27b_32k_ab.py`
- `tools/bench/run_qsa27b_kvstream_bench.py`

tools/convert/assets (3)

- `tools/convert/assets/gdn_controls_bf16.manifest.json`
- `tools/convert/assets/indexer_tensors-long-16k-1M-heavy.manifest.json`
- `tools/convert/assets/indexer_tensors.manifest.json`

tools/convert (6)

- `tools/convert/convert_qsa27b.py`
- `tools/convert/extract_gdn_controls.py`
- `tools/convert/extract_indexer_tensors.py`
- `tools/convert/extract_long_16k_indexer.py`
- `tools/convert/qsa_gguf.py`
- `tools/convert/qsa_graft_recipe.py`

### Modified

Root (1)

- `README.md`

.github/scripts (1)

- `.github/scripts/build-object-shard.py`

apps/cli (3)

- `apps/cli/main.cpp`
- `apps/cli/options.cpp`
- `apps/cli/options.h`

apps/perplexity (1)

- `apps/perplexity/main.cpp`

cmake (1)

- `cmake/NinferTargets.cmake`

docs (2)

- `docs/cli.md`
- `docs/serving.md`

docs/maintainer (1)

- `docs/maintainer/qwen4-exp-model.md`

include/ninfer (2)

- `include/ninfer/base.h`
- `include/ninfer/engine_options.h`

include/ninfer/observability (2)

- `include/ninfer/observability/execution.h`
- `include/ninfer/observability/resources.h`

include/ninfer/ops (4)

- `include/ninfer/ops/kv_stream.h`
- `include/ninfer/ops/qsa_indexer.h`
- `include/ninfer/ops/rope.h`
- `include/ninfer/ops/sparse_attention.h`

src/models/qwen3_5 (4)

- `src/models/qwen3_5/config.cpp`
- `src/models/qwen3_5/config.h`
- `src/models/qwen3_5/program_sources.cmake`
- `src/models/qwen3_5/weights.h`

src/models/qwen3_5/execution (5)

- `src/models/qwen3_5/execution/attention.cpp`
- `src/models/qwen3_5/execution/parameters.cpp`
- `src/models/qwen3_5/execution/parameters.h`
- `src/models/qwen3_5/execution/text.cpp`
- `src/models/qwen3_5/execution/text.h`

src/models/qwen3_5/frontend (1)

- `src/models/qwen3_5/frontend/frontend.cpp`

src/models/qwen3_5/load (1)

- `src/models/qwen3_5/load/text.cpp`

src/models/qwen3_5/program (9)

- `src/models/qwen3_5/program/context.h`
- `src/models/qwen3_5/program/decode.cpp`
- `src/models/qwen3_5/program/graphs.cpp`
- `src/models/qwen3_5/program/prefill.cpp`
- `src/models/qwen3_5/program/program.cpp`
- `src/models/qwen3_5/program/program.h`
- `src/models/qwen3_5/program/program_impl.cpp`
- `src/models/qwen3_5/program/program_impl.h`
- `src/models/qwen3_5/program/runtime_types.h`

src/models/qwen3_5/program/planning (3)

- `src/models/qwen3_5/program/planning/request_plan.cpp`
- `src/models/qwen3_5/program/planning/startup.cpp`
- `src/models/qwen3_5/program/planning/startup.h`

src/models/qwen3_5/program/prefix (3)

- `src/models/qwen3_5/program/prefix/hybrid_cache.cpp`
- `src/models/qwen3_5/program/prefix/hybrid_cache.h`
- `src/models/qwen3_5/program/prefix/hybrid_program.cpp`

src/models/qwen3_5/program/speculative (2)

- `src/models/qwen3_5/program/speculative/mtp.cpp`
- `src/models/qwen3_5/program/speculative/target_verification.cpp`

src/models/qwen3_5/program/storage (3)

- `src/models/qwen3_5/program/storage/context.cpp`
- `src/models/qwen3_5/program/storage/kv_store.h`
- `src/models/qwen3_5/program/storage/session_snapshot.cpp`

src/models/qwen3_5/program/transactions (2)

- `src/models/qwen3_5/program/transactions/commit.cpp`
- `src/models/qwen3_5/program/transactions/materialization.cpp`

src/models/qwen3_5/state (3)

- `src/models/qwen3_5/state/decoder_state.h`
- `src/models/qwen3_5/state/state_image.cpp`
- `src/models/qwen3_5/state/state_image.h`

src/models/qwen4_exp (1)

- `src/models/qwen4_exp/executor.cpp`

NVFP4 W4A16 fused projections (4)

- `src/ops/attn_input_proj/nvfp4/nvfp4_attn_input_a16.cu`
- `src/ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_a16.cu`
- `src/ops/linear_add/nvfp4/nvfp4_linear_add_a16.cu`
- `src/ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_a16_mma.cu`

src/ops/kv_stream (1)

- `src/ops/kv_stream/kv_stream.cu`

src/ops/launcher (1)

- `src/ops/launcher/rope.cu`

src/ops/qsa_indexer (1)

- `src/ops/qsa_indexer/qsa_indexer.cu`

src/ops/sparse_attention (1)

- `src/ops/sparse_attention/sparse_attention.cu`

src/product (1)

- `src/product/kv_resident_options.h`

src/runtime/contract (1)

- `src/runtime/contract/resources.h`

src/runtime/engine (5)

- `src/runtime/engine/engine.cpp`
- `src/runtime/engine/engine_core.h`
- `src/runtime/engine/kv_capacity.cpp`
- `src/runtime/engine/model_instance.cpp`
- `src/runtime/engine/prefill_pacing.h`

src/serve (6)

- `src/serve/generation_service.cpp`
- `src/serve/generation_service.h`
- `src/serve/operational_log.cpp`
- `src/serve/request_log.cpp`
- `src/serve/serve_options.cpp`
- `src/serve/serve_options.h`

tests (5)

- `tests/test_cli_options.cpp`
- `tests/test_context_cache_defaults.cpp`
- `tests/test_kv_capacity.cpp`
- `tests/test_prefill_pacing.cpp`
- `tests/test_serve_options.cpp`

tests/convert (1)

- `tests/convert/test_gguf_blocks.py`

tests/models/qwen3_5 (3)

- `tests/models/qwen3_5/test_engine_hybrid_prefix_real.cpp`
- `tests/models/qwen3_5/test_state_image_layout.cpp`
- `tests/models/qwen3_5/tests.cmake`

tests/ops (3)

- `tests/ops/test_kv_stream.cpp`
- `tests/ops/test_qsa_indexer.cpp`
- `tests/ops/test_sparse_attention.cpp`

tools/convert (3)

- `tools/convert/__main__.py`
- `tools/convert/gguf_blocks.py`
- `tools/convert/qwen3_5.py`
