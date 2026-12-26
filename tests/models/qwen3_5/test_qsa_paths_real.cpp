// Real-artifact scenarios for the Qwen3.8-27B QSA non-streamed Hybrid and RAM-streamed paths.
// Requires NINFER_TEST_ARTIFACT pointing at an artifact carrying the QSA block indexer.
// Optional environment:
//   NINFER_QSA_REAL_SCENARIO   all (default) | chunk | hybrid-taps | stream-store |
//                              branches-hybrid | branches-stream
//   NINFER_QSA_LOOKAHEAD       0 (default), 4 or 8: selection lookahead for the engine under test
//   NINFER_QSA_KV_DTYPE        int8 (default) or bf16

#include "ninfer/engine.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <fstream>
#include <iostream>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <chrono>
#include <tuple>
#include <utility>
#include <vector>

namespace {

constexpr std::array<ninfer::TokenId, 5> kReadout{9, 13, 220, 1000, 4000};
constexpr float kLogitTolerance = 0.26F;

std::uint32_t env_u32(const char* name, std::uint32_t fallback) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0') { return fallback; }
    return static_cast<std::uint32_t>(std::strtoul(raw, nullptr, 10));
}

std::vector<ninfer::TokenId> synthetic_tokens(std::size_t count, std::uint32_t seed) {
    std::vector<ninfer::TokenId> tokens;
    tokens.reserve(count);
    std::uint32_t state = seed * 2654435761U + 1U;
    for (std::size_t i = 0; i < count; ++i) {
        state = state * 1664525U + 1013904223U;
        tokens.push_back(static_cast<ninfer::TokenId>(1000U + (state >> 8U) % 30000U));
    }
    return tokens;
}

ninfer::RequestOptions greedy(std::uint32_t outputs, bool logprobs, bool allow_reuse = true) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = allow_reuse;
    options.execution.logprobs                = logprobs;
    options.stop.include_model_defaults       = false;
    return options;
}

ninfer::RequestOptions greedy_readout(std::uint32_t outputs, bool allow_reuse) {
    ninfer::RequestOptions options = greedy(outputs, true, allow_reuse);
    options.execution.readout_tokens.assign(kReadout.begin(), kReadout.end());
    return options;
}

ninfer::EngineOptions qsa_options(const char* artifact, ninfer::ContextCacheMode mode,
                                  bool cache_enabled, std::uint32_t max_concurrency,
                                  std::uint32_t max_context, std::uint32_t kv_pool_tokens,
                                  std::uint32_t prefill_chunk,
                                  std::optional<std::uint32_t> kv_resident,
                                  std::optional<std::size_t> host_bytes,
                                  std::uint32_t lookahead, ninfer::KvCacheStorage kv_dtype) {
    ninfer::EngineOptions options;
    options.artifact_path           = artifact;
    options.qwen38_27b_qsa          = true;
    options.max_context             = max_context;
    options.kv_capacity             = ninfer::KvCapacityPolicy::explicit_capacity(kv_pool_tokens);
    options.kv_cache                = kv_dtype;
    options.kv_cache_automatic      = false;
    options.prefill_chunk           = prefill_chunk;
    options.max_concurrency         = max_concurrency;
    options.max_pending_requests    = std::max<std::uint32_t>(4, max_concurrency * 2);
    options.speculative.backend     = ninfer::SpeculativeBackend::None;
    options.qsa_lookahead_distance  = lookahead;
    options.kv_resident_positions   = kv_resident;
    options.context_cache.enabled   = cache_enabled;
    options.context_cache.mode      = mode;
    if (host_bytes) { options.context_cache.host_cache_budget_bytes = *host_bytes; }
    if (cache_enabled && mode == ninfer::ContextCacheMode::Hybrid) {
        options.context_cache.hybrid.tap_ladder_tokens   = 65536;
        options.context_cache.hybrid.tap_min_gap_tokens  = 64;
    }
    return options;
}

int check(bool ok, const std::string& message) {
    if (ok) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

float logprob_gap(const ninfer::TokenLogprob& a, const ninfer::TokenLogprob& b, float& readout_gap) {
    float worst = std::fabs(a.logprob - b.logprob);
    readout_gap = 0.0F;
    if (a.readout.size() == b.readout.size()) {
        for (std::size_t i = 0; i < a.readout.size(); ++i) {
            readout_gap = std::max(readout_gap, std::fabs(a.readout[i] - b.readout[i]));
        }
        worst = std::max(worst, readout_gap);
    } else if (!a.readout.empty() || !b.readout.empty()) {
        readout_gap = 1000.0F;
        worst       = 1000.0F;
    }
    return worst;
}

// Gap A: with prefill_chunk=256 a 1501-token prompt spans 6 chunks; chunking must not skip the
// last full-attention layer's indexer append. Sparse prefill (--qsa-prefill) reads that pooled
// state on every following chunk, and decode reads it again on every step.
int scenario_chunk(const char* artifact, std::uint32_t lookahead, ninfer::KvCacheStorage kv_dtype) {
    const std::vector<ninfer::TokenId> prompt = synthetic_tokens(1501, 11);
    const auto run = [&](std::uint32_t chunk, bool sparse_prefill) {
        ninfer::EngineOptions options = qsa_options(
            artifact, ninfer::ContextCacheMode::Hybrid, false, 1, 8192, 8192, chunk, std::nullopt,
            std::nullopt, lookahead, kv_dtype);
        options.qsa_prefill = sparse_prefill;
        ninfer::Engine engine(std::move(options));
        ninfer::RequestOptions req = greedy_readout(16, false);
        return engine.generate(engine.prepare_tokens(prompt, true, false, true), req);
    };

    int failures = 0;
    for (const bool sparse_prefill : {true, false}) {
        const ninfer::GenerationResult multi  = run(256, sparse_prefill);
        const ninfer::GenerationResult single = run(2048, sparse_prefill);
        float readout_gap                     = 0.0F;
        const float gap = logprob_gap(multi.content_logprobs.at(0),
                                      single.content_logprobs.at(0), readout_gap);
        std::size_t same_tokens = 0;
        while (same_tokens < multi.generated_token_ids.size() &&
               same_tokens < single.generated_token_ids.size() &&
               multi.generated_token_ids[same_tokens] == single.generated_token_ids[same_tokens]) {
            ++same_tokens;
        }
        std::cout << "chunk: qsa_prefill=" << sparse_prefill
                  << " first_id multi=" << multi.content_logprobs.at(0).id
                  << " single=" << single.content_logprobs.at(0).id
                  << " worst_logprob_gap=" << gap << " greedy_prefix_match=" << same_tokens << "/16\n";
        failures += check(gap <= kLogitTolerance && readout_gap <= kLogitTolerance,
                          "multi-chunk QSA prefill diverged from single-chunk prefill");
        failures += check(multi.content_logprobs.at(0).id == single.content_logprobs.at(0).id,
                          "multi-chunk and single-chunk QSA prefill picked different first tokens");
    }
    return failures;
}

ninfer::PromptInput marker_prompt(const std::string& m1, const std::string& m2, bool with_marker) {
    ninfer::ChatMessage first;
    first.role = ninfer::ChatRole::User;
    first.parts.push_back(ninfer::MessagePart{
        .kind = ninfer::MessagePartKind::Text, .text = m1, .media = {}});
    ninfer::ChatMessage second;
    second.role = ninfer::ChatRole::User;
    second.parts.push_back(ninfer::MessagePart{
        .kind = ninfer::MessagePartKind::Text, .text = m2, .media = {}});
    ninfer::PromptInput input;
    input.messages              = {first, second};
    input.options.enable_thinking = false;
    input.context_cache.allow_engine_automatic_shared_prefixes = false;
    input.context_cache.update_session_index                   = false;
    if (with_marker) {
        ninfer::PromptCacheMarker marker;
        marker.after_message_count = 1;
        marker.kind                = ninfer::PromptCacheMarkerKind::SharedStablePrefix;
        marker.evidence            = ninfer::SharedCandidateEvidence::ExplicitBoundary;
        marker.location            = ninfer::PromptCacheMarkerLocation::MessageBoundary;
        input.context_cache.markers.push_back(marker);
    }
    return input;
}

// Gaps B and C: an explicit Exact tap after message 1 with F % 4 != 0 forces a chunk split at F
// (in-pass taps are off for QSA) and a snapshot carrying the shared per-lane QSA planes. A later
// request resumes that snapshot from its Host replica (QSA Host image + lane planes H2D) after a
// pressure prompt overwrote both Device blocks and the lane's live QSA planes. Resuming at the
// same frontier F with the same chunk size as an unconstrained Device/hybrid resume must give
// the same greedy tokens.
int scenario_hybrid_taps(const char* artifact, std::uint32_t lookahead,
                         ninfer::KvCacheStorage kv_dtype) {
    std::string base_m1;
    for (int i = 0; i < 120; ++i) {
        base_m1 += "Parcel " + std::to_string(i * 17 % 41) + " moved through depot " +
                   std::to_string(i * 7 % 23) + " before noon. ";
    }

    int failures = 0;
    const auto run_pair = [&](const std::string& m1, bool constrained, bool pressure) {
        ninfer::EngineOptions options = qsa_options(
            artifact, ninfer::ContextCacheMode::Hybrid, true, 1, 4096,
            constrained ? 4096U : 16384U, 512, std::nullopt, std::size_t{2} << 30, lookahead,
            kv_dtype);
        if (constrained) { options.context_cache.hybrid.device_snapshot_slots = 2; }
        ninfer::Engine engine(std::move(options));
        const ninfer::GenerationResult seed =
            engine.generate(engine.prepare(marker_prompt(m1, "Seed question A: list two primes.", true)),
                            greedy(8, false, true));
        (void)seed;
        // QSA snapshot restores require the Host replica to be fully written (CopyState::Resident);
        // a QSA StateImage is ~150 MiB over PCIe, so give async host writes ample time to land.
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
        if (pressure) {
            (void)engine.generate(engine.prepare_tokens(synthetic_tokens(3900, 77), true, false, true),
                                  greedy(4, false, true));
            std::this_thread::sleep_for(std::chrono::milliseconds(400));
        }
        const ninfer::RuntimeStats before = engine.runtime_stats();
        const ninfer::GenerationResult out = engine.generate(
            engine.prepare(marker_prompt(m1, "Follow-up question B: name three rivers.", true)),
            greedy(24, true, true));
        const ninfer::RuntimeStats after = engine.runtime_stats();
        return std::make_tuple(out, after.hybrid_host_image_restores - before.hybrid_host_image_restores,
                               after.hybrid_host_block_restores - before.hybrid_host_block_restores);
    };

    // Discover marker resume frontiers on an unconstrained Hybrid engine, choosing one whose
    // frontier is a multiple of 4 and one whose frontier is not.
    std::optional<std::string> m1_aligned, m1_unaligned;
    std::uint32_t f_aligned = 0, f_unaligned = 0;
    {
        ninfer::EngineOptions probe_options = qsa_options(
            artifact, ninfer::ContextCacheMode::Hybrid, true, 1, 8192, 32768, 512, std::nullopt,
            std::size_t{2} << 30, lookahead, kv_dtype);
        ninfer::Engine probe(std::move(probe_options));
        for (int k = 0; k < 48 && (!m1_aligned || !m1_unaligned); ++k) {
            // Append k extra words so m1's token count (and thus the message-1 boundary F) shifts
            // across token residues modulo 4; replacing a 4-digit number kept the length constant.
            std::string extra;
            for (int j = 0; j <= k % 12; ++j) { extra += " pad"; }
            const std::string m1 = base_m1 + " extra detail token group" + extra + " end";
            const ninfer::GenerationResult seed = probe.generate(
                probe.prepare(marker_prompt(m1, "Probe seed question A.", true)), greedy(4, false, true));
            (void)seed;
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            const ninfer::GenerationResult resume = probe.generate(
                probe.prepare(marker_prompt(m1, "Probe follow-up question B.", true)),
                greedy(4, false, true));
            const std::uint32_t frontier = resume.reused_prompt_tokens;
            std::cout << "hybrid-taps probe k=" << k << " reused=" << frontier
                      << " path=" << static_cast<int>(resume.prefix_reuse_path) << '\n';
            if (frontier == 0) { continue; }
            if (frontier % 4 == 0 && !m1_aligned) {
                m1_aligned = m1;
                f_aligned  = frontier;
            } else if (frontier % 4 != 0 && !m1_unaligned) {
                m1_unaligned = m1;
                f_unaligned  = frontier;
            }
        }
    }
    failures += check(m1_aligned.has_value() && f_aligned > 0,
                      "hybrid-taps found no aligned marker resume frontier");
    failures += check(m1_unaligned.has_value() && f_unaligned > 0 && f_unaligned % 4 != 0,
                      "hybrid-taps found no non-multiple-of-4 marker resume frontier");

    for (int which = 0; which < 2; ++which) {
        const std::optional<std::string>& chosen = which == 0 ? m1_aligned : m1_unaligned;
        if (!chosen) { continue; }
        const auto [dev_out, dev_img, dev_blk] = run_pair(*chosen, false, false);
        const auto [host_out, host_img, host_blk] = run_pair(*chosen, true, true);
        (void)dev_blk;
        (void)host_blk;
        std::cout << "hybrid-taps case " << which << " dev_reused=" << dev_out.reused_prompt_tokens
                  << " host_reused=" << host_out.reused_prompt_tokens
                  << " host_img_restores=" << host_img << " dev_img_restores=" << dev_img
                  << " tokens_equal=" << (dev_out.generated_token_ids == host_out.generated_token_ids)
                  << '\n';
        failures += check(dev_out.reused_prompt_tokens > 0 &&
                              host_out.reused_prompt_tokens == dev_out.reused_prompt_tokens,
                          "constrained QSA Hybrid resume did not resume at the same frontier");
        if (which == 1) {
            failures += check(host_out.reused_prompt_tokens % 4 != 0,
                              "unaligned QSA tap frontier was rounded to a multiple of 4");
        }
        failures += check(host_img > 0, "QSA Hybrid resume did not restore from a Host image replica");
        failures += check(dev_out.generated_token_ids == host_out.generated_token_ids &&
                              !host_out.generated_token_ids.empty(),
                          "QSA Host-replica restore generated different greedy tokens");
        float rg = 0.0F;
        const float gap = logprob_gap(host_out.content_logprobs.at(0),
                                      dev_out.content_logprobs.at(0), rg);
        failures += check(gap <= kLogitTolerance && rg <= kLogitTolerance,
                          "QSA Host-replica restore first-token logprobs differ from Device resume");
    }
    return failures;
}

// RAM streaming qsa_store_ cold prefix reuse: three sessions over two lanes evict session 1's
// live lane state; session 1's next turn then resumes from the store image (lane KV planes +
// StateImage including QSA region) instead of recomputing from root.
int scenario_stream_store(const char* artifact, std::uint32_t lookahead,
                          ninfer::KvCacheStorage kv_dtype) {
    int failures = 0;
    std::vector<ninfer::GenerationResult> resumed;
    std::vector<std::vector<ninfer::TokenId>> turn2_prompts;
    const std::array<std::vector<ninfer::TokenId>, 3> prompts{
        synthetic_tokens(3201, 21), synthetic_tokens(3301, 22), synthetic_tokens(3403, 23)};
    {
        ninfer::EngineOptions options = qsa_options(
            artifact, ninfer::ContextCacheMode::Qsa, true, 2, 16384, 32768, 512, 1536,
            std::size_t{2} << 30, lookahead, kv_dtype);
        ninfer::Engine engine(std::move(options));

    std::array<std::vector<ninfer::TokenId>, 3> ledgers;
    for (std::size_t i = 0; i < 3; ++i) {
        ninfer::RequestOptions req = greedy(12, true, true);
        const ninfer::GenerationResult r =
            engine.generate(engine.prepare_tokens(prompts[i], true, false, true), req);
        ledgers[i] = prompts[i];
        ledgers[i].insert(ledgers[i].end(), r.generated_token_ids.begin(),
                          r.generated_token_ids.end());
        std::cout << "stream-store turn1 session=" << i << " tokens=" << prompts[i].size()
                  << " reused=" << r.reused_prompt_tokens << '\n';
    }

    for (std::size_t round = 0; round < 2; ++round) {
        for (std::size_t i = 0; i < 2; ++i) {
            const std::vector<ninfer::TokenId> extra = synthetic_tokens(173 + round * 37, 300 + i);
            std::vector<ninfer::TokenId> t2 = ledgers[i];
            t2.insert(t2.end(), extra.begin(), extra.end());
            ninfer::RequestOptions req = greedy_readout(16, true);
            const ninfer::GenerationResult r =
                engine.generate(engine.prepare_tokens(t2, true, false, true), req);
            std::cout << "stream-store resume round=" << round << " session=" << i
                      << " prompt_tokens=" << t2.size() << " reused=" << r.reused_prompt_tokens
                      << " path=" << static_cast<int>(r.prefix_reuse_path) << '\n';
            failures += check(r.reused_prompt_tokens >= prompts[i].size() - 128U,
                              "RAM streaming turn did not reuse stored prefix after lane churn");
            resumed.push_back(r);
            turn2_prompts.push_back(t2);
        }
    }

    } // main streamed engine destroyed here: frees its ~16 GiB of GPU memory before reference loads

    // Root-only non-streamed QSA reference on a separate engine (no cache, no streaming).
    {
        ninfer::EngineOptions ref_options = qsa_options(
            artifact, ninfer::ContextCacheMode::Hybrid, false, 1, 16384, 16384, 512, std::nullopt,
            std::nullopt, lookahead, kv_dtype);
        ninfer::Engine ref_engine(std::move(ref_options));
        for (std::size_t i = 0; i < resumed.size(); ++i) {
            ninfer::RequestOptions req = greedy_readout(16, false);
            const ninfer::GenerationResult ref = ref_engine.generate(
                ref_engine.prepare_tokens(turn2_prompts[i], true, false, true), req);
            float rg = 0.0F;
            const float gap = logprob_gap(resumed[i].content_logprobs.at(0),
                                          ref.content_logprobs.at(0), rg);
            std::size_t same = 0;
            while (same < resumed[i].generated_token_ids.size() &&
                   same < ref.generated_token_ids.size() &&
                   resumed[i].generated_token_ids[same] == ref.generated_token_ids[same]) {
                ++same;
            }
            std::cout << "stream-store oracle case=" << i << " gap=" << gap
                      << " greedy_prefix_match=" << same << "/" << ref.generated_token_ids.size()
                      << '\n';
            failures += check(gap <= kLogitTolerance && rg <= kLogitTolerance,
                              "RAM streaming store resume diverged from cold root-only QSA");
        }
    }
    return failures;
}

int compare_reads(const std::vector<ninfer::TokenLogprob>& a,
                  const std::vector<ninfer::TokenLogprob>& b, const char* label) {
    int failures = 0;
    if (a.size() != b.size()) {
        return check(false, std::string(label) + " count mismatch");
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        float rg         = 0.0F;
        const float gap  = logprob_gap(a[i], b[i], rg);
        if (a[i].id != b[i].id || gap > kLogitTolerance || rg > kLogitTolerance) {
            ++failures;
            std::cerr << "FAIL: " << label << " branch=" << i << " id a=" << a[i].id
                      << " b=" << b[i].id << " logprob a=" << a[i].logprob
                      << " b=" << b[i].logprob << " worst_gap=" << gap << '\n';
        }
    }
    return failures;
}

// Problem 2: submit_branches writes branch tail/axes into scratch, never into persistent lane
// indexer tail/tail_axes. Covers all four shared-prefix residues mod 4, suffix lengths of all
// four residues, branches followed by non-reused reads on the same engine, and prefix-reused
// continuation after branches.
int scenario_branches(const char* artifact, ninfer::ContextCacheMode mode,
                      std::uint32_t lookahead, ninfer::KvCacheStorage kv_dtype) {
    const bool stream = mode == ninfer::ContextCacheMode::Qsa;
    ninfer::EngineOptions options = qsa_options(
        artifact, mode, true, 2, 16384, 32768, 512, stream ? std::optional<std::uint32_t>{1536}
                                                          : std::nullopt,
        stream ? std::optional<std::size_t>{std::size_t{2} << 30}
               : std::optional<std::size_t>{std::size_t{1} << 30},
        lookahead, kv_dtype);
    ninfer::Engine engine(std::move(options));
    int failures = 0;
    failures += check(engine.runs_branches(), "QSA engine reports runs_branches() == false");
    if (failures != 0) { return failures; }

    for (int r = 0; r < 4; ++r) {
        const std::uint32_t prefix_len = 2600U + static_cast<std::uint32_t>(r);
        const std::vector<ninfer::TokenId> shared = synthetic_tokens(prefix_len, 40 + r);
        std::array<std::vector<ninfer::TokenId>, 4> full;
        const std::array<std::size_t, 4> suffix_lens{16, 21, 27, 30}; // mod 4: 0,1,3,2
        for (std::size_t j = 0; j < 4; ++j) {
            full[j] = shared;
            std::vector<ninfer::TokenId> suffix = synthetic_tokens(suffix_lens[j], 200 + j);
            suffix[0] = static_cast<ninfer::TokenId>(5000 + static_cast<int>(j) * 37 + r);
            full[j].insert(full[j].end(), suffix.begin(), suffix.end());
        }

        std::vector<ninfer::TokenLogprob> alone, after;
        for (std::size_t j = 0; j < 4; ++j) {
            const ninfer::GenerationResult r_alone = engine.generate(
                engine.prepare_tokens(full[j], true, false, true), greedy_readout(1, false));
            alone.push_back(r_alone.content_logprobs.at(0));
        }

        std::vector<ninfer::GenerationBranch> branches;
        branches.reserve(4);
        for (std::size_t j = 0; j < 4; ++j) {
            branches.push_back(ninfer::GenerationBranch{
                .prompt = engine.prepare_tokens(full[j], true, false, true),
                .readout_tokens = std::vector<ninfer::TokenId>(kReadout.begin(), kReadout.end())});
        }
        ninfer::RequestOptions req_branches = greedy(1, true, true);
        const ninfer::GenerationResult branched =
            engine.submit_branches(std::move(branches), req_branches).wait();

        std::vector<ninfer::TokenLogprob> branched_lps;
        bool lengths_ok = branched.branches.size() == 4;
        for (std::size_t j = 0; j < branched.branches.size(); ++j) {
            branched_lps.push_back(branched.branches[j].first);
            lengths_ok = lengths_ok && branched.branches[j].prompt_tokens == full[j].size();
        }
        failures += check(lengths_ok, "branches result count or prompt_tokens mismatch");

        for (std::size_t j = 0; j < 4; ++j) {
            const ninfer::GenerationResult r_after = engine.generate(
                engine.prepare_tokens(full[j], true, false, true), greedy_readout(1, false));
            after.push_back(r_after.content_logprobs.at(0));
        }

        std::cout << "branches mode=" << (stream ? "stream" : "hybrid")
                  << " lookahead=" << lookahead << " shared_prefix=" << prefix_len
                  << " (mod 4 = " << (prefix_len % 4) << ")" << '\n';
        failures += compare_reads(alone, branched_lps, "branches-vs-alone-before");
        failures += compare_reads(alone, after, "after-branches-vs-alone-before");

        // A prefix-reusing continuation on the same lane right after branches must also agree
        // with a non-reused read of that continuation.
        std::vector<ninfer::TokenId> cont = full[0];
        const std::vector<ninfer::TokenId> tail_tokens = synthetic_tokens(47, 900 + r);
        cont.insert(cont.end(), tail_tokens.begin(), tail_tokens.end());
        const ninfer::GenerationResult reused_cont = engine.generate(
            engine.prepare_tokens(cont, true, false, true), greedy_readout(4, true));
        const ninfer::GenerationResult cold_cont = engine.generate(
            engine.prepare_tokens(cont, true, false, true), greedy_readout(4, false));
        float rg = 0.0F;
        const float gap = logprob_gap(reused_cont.content_logprobs.at(0),
                                      cold_cont.content_logprobs.at(0), rg);
        std::cout << "branches post-branch continuation reused="
                  << reused_cont.reused_prompt_tokens << " gap=" << gap << '\n';
        failures += check(gap <= kLogitTolerance && rg <= kLogitTolerance,
                          "post-branch prefix-reused continuation diverged from cold read");
    }
    return failures;
}

int scenario_stream_cleanup(const char* artifact, std::uint32_t lookahead,
                            ninfer::KvCacheStorage kv_dtype) {
    std::mutex diag_mutex;
    std::vector<std::string> store_warnings;
    {
        ninfer::EngineOptions options = qsa_options(
            artifact, ninfer::ContextCacheMode::Qsa, true, 2, 16384, 32768, 512, 1536,
            std::size_t{2} << 30, lookahead, kv_dtype);
        options.diagnostic_observer.callback = [&](const ninfer::Diagnostic& diagnostic) {
            if (diagnostic.message.find("without an owner") != std::string::npos ||
                diagnostic.message.find("rebuilt the context stores") != std::string::npos) {
                std::lock_guard<std::mutex> lock(diag_mutex);
                store_warnings.push_back(diagnostic.message);
            }
        };
        ninfer::Engine engine(std::move(options));
        std::vector<ninfer::TokenId> prompt = synthetic_tokens(600, 41);
        for (int turn = 0; turn < 2; ++turn) {
            if (turn == 1) {
                const std::vector<ninfer::TokenId> extra = synthetic_tokens(37, 42);
                prompt.insert(prompt.end(), extra.begin(), extra.end());
            }
            ninfer::RequestOptions req = greedy_readout(8, true);
            const ninfer::GenerationResult result =
                engine.generate(engine.prepare_tokens(prompt, true, false, true), req);
            if (result.generated_token_ids.size() != 8) {
                return check(false, "stream-cleanup turn did not generate 8 tokens");
            }
        }
    }
    std::size_t warnings = 0;
    std::string detail;
    {
        std::lock_guard<std::mutex> lock(diag_mutex);
        warnings = store_warnings.size();
        if (!store_warnings.empty()) { detail = store_warnings.front(); }
    }
    return check(warnings == 0,
                 "RAM-streamed QSA shutdown left unowned store state (" +
                     std::to_string(warnings) + "): " + detail);
}

// Whole-prompt snapshot reuse (regenerate the exact same prompt on one lane so the prompt-end
// snapshot's whole-prompt frontier N equals prompt_tokens and suffix prefill is 0): before the
// fix, text_address.committed_frontier stayed 0 and Begin trim threw on frontier > committed.
int scenario_stream_whole_resume(const char* artifact, std::uint32_t lookahead,
                                 ninfer::KvCacheStorage kv_dtype) {
    ninfer::EngineOptions options = qsa_options(
        artifact, ninfer::ContextCacheMode::Qsa, true, 1, 16384, 16384, 512, 2048,
        std::size_t{2} << 30, lookahead, kv_dtype);
    ninfer::Engine engine(std::move(options));
    int failures = 0;
    for (const std::uint32_t n : {1801U, 2404U}) {
        const std::vector<ninfer::TokenId> prompt = synthetic_tokens(n, 77 + n);
        const ninfer::GenerationResult r1 = engine.generate(
            engine.prepare_tokens(prompt, true, false, true), greedy(8, false, true));
        const ninfer::GenerationResult r2 = engine.generate(
            engine.prepare_tokens(prompt, true, false, true), greedy(8, true, true));
        std::cout << "stream-whole-resume n=" << n << " r1_reused=" << r1.reused_prompt_tokens
                  << " r2_reused=" << r2.reused_prompt_tokens
                  << " path=" << static_cast<int>(r2.prefix_reuse_path)
                  << " gen=" << r2.generated_token_ids.size()
                  << " content_lps=" << r2.content_logprobs.size() << '\n';
        failures += check(r2.generated_token_ids.size() == 8,
                          "whole-prompt regenerate did not produce 8 tokens");
        failures += check(r2.reused_prompt_tokens >= n,
                          "whole-prompt regenerate did not reuse the full prompt prefix");
    }
    return failures;
}

// RAM-streamed QSA and VRAM PPL cross-check via Generation Engine prompt_logprobs on the exact
// first disjoint window (tokens[0..context), scored targets 1..context-1, 65,535 tokens), matching
// ninfer-perplexity's mean_nll / exp(mean_nll) convention. Env-driven; not part of `all`.
int scenario_stream_ppl(const char* artifact, std::uint32_t lookahead) {
    const std::string mode = [] {
        const char* v = std::getenv("NINFER_QSA_PPL_MODE");
        return v != nullptr ? std::string(v) : std::string("stream");
    }();
    const bool sparse_prefill = env_u32("NINFER_QSA_PPL_SPARSE", 0) != 0;
    const std::uint32_t kv_resident = env_u32("NINFER_QSA_PPL_KV_RESIDENT", 16384);
    const std::uint32_t context = env_u32("NINFER_QSA_PPL_CONTEXT", 65536);
    const char* text_env = std::getenv("NINFER_QSA_PPL_TEXT");
    const std::string text_path = text_env != nullptr && *text_env != '\0'
                                      ? text_env
                                      : "/run/media/cz/Files3/temp_script/qsa_64k_matrix/wikitext-00-01.txt";
    std::ifstream in(text_path, std::ios::binary);
    if (!in) { return check(false, "cannot open PPL text file: " + text_path); }
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    ninfer::EngineOptions options;
    options.artifact_path          = artifact;
    options.qwen38_27b_qsa         = mode != "dense";
    options.max_context            = context;
    options.kv_capacity            = ninfer::KvCapacityPolicy::explicit_capacity(context);
    options.kv_cache               = ninfer::KvCacheStorage::BFloat16;
    options.kv_cache_automatic     = false;
    options.prefill_chunk          = 1024;
    options.max_concurrency        = 1;
    options.max_pending_requests   = 2;
    options.speculative.backend    = ninfer::SpeculativeBackend::None;
    options.enable_vision          = false;
    options.cuda_graph_mode        = ninfer::CudaGraphMode::Off;
    options.prompt_logprobs        = true;
    options.qsa_top_blocks         = mode == "dense" ? 0U : 512U;
    options.qsa_prefill            = sparse_prefill && mode != "dense";
    options.qsa_lookahead_distance = mode == "dense" ? 0U : lookahead;
    if (mode == "stream") {
        options.context_cache.enabled = true;
        options.context_cache.mode    = ninfer::ContextCacheMode::Qsa;
        options.kv_resident_positions = kv_resident;
        options.context_cache.host_cache_budget_bytes.reset();
    } else if (mode == "vram") {
        options.context_cache.enabled = false;
        options.context_cache.mode    = ninfer::ContextCacheMode::Hybrid;
        options.kv_resident_positions = 0;
    } else if (mode == "dense") {
        options.context_cache.enabled = false;
        options.context_cache.mode    = ninfer::ContextCacheMode::Hybrid;
        options.kv_resident_positions.reset();
    } else {
        return check(false, "unknown NINFER_QSA_PPL_MODE: " + mode);
    }

    ninfer::Engine engine(std::move(options));
    if (!engine.scores_prompts()) { return check(false, "Engine did not enable scores_prompts()"); }
    const std::vector<ninfer::TokenId> tokens = engine.tokenize_text(text);
    if (tokens.size() < context) { return check(false, "tokenized text shorter than one window"); }
    const std::vector<ninfer::TokenId> window(tokens.begin(), tokens.begin() + context);

    ninfer::RequestOptions req;
    req.execution.requested_output_tokens = 0;
    req.execution.prompt_logprobs         = true;
    req.execution.allow_prefix_reuse      = false;
    req.execution.sampling.temperature    = 0.0F;
    req.stop.include_model_defaults       = false;
    const ninfer::GenerationResult out =
        engine.generate(engine.prepare_tokens(window, false, false, true), req);
    if (out.prompt_logprobs.size() != context) {
        return check(false, "prompt_logprobs record count != context window");
    }
    double total_nll = 0.0;
    std::size_t scored = 0;
    for (std::size_t i = 1; i < context; ++i) {
        const float lp = out.prompt_logprobs[i].logprob;
        if (!std::isfinite(lp)) { return check(false, "non-finite prompt_logprobs entry"); }
        total_nll -= static_cast<double>(lp);
        ++scored;
    }
    const double mean_nll = total_nll / static_cast<double>(scored);
    const double ppl      = std::exp(mean_nll);
    std::cout << std::setprecision(12)
              << "stream-ppl-json {\"ppl\": " << ppl << ", \"mean_nll\": " << mean_nll
              << ", \"scored_tokens\": " << scored << ", \"input_tokens\": " << tokens.size()
              << "}" << std::endl;
    return 0;
}

// Diagnostic-only prefill driver on Generation Engine (VRAM or RAM-streamed QSA) over the exact
// first 65,536 raw tokens of wikitext (tokenize_text, no chat template offset), so every diagnostic
// sample position 57537..65035 occurs in prefill on identical token ids to ninfer-perplexity.
// Runs only when NINFER_QSA_REAL_SCENARIO=stream-diag-prefill and NINFER_QSA_DIAG_DIR is set.
int scenario_stream_diag_prefill(const char* artifact, std::uint32_t lookahead) {
    const bool stream = [] {
        const char* v = std::getenv("NINFER_QSA_PPL_MODE");
        return v == nullptr || std::string_view(v) != "vram";
    }();
    const std::uint32_t kv_resident = env_u32("NINFER_QSA_PPL_KV_RESIDENT", 16384);
    const std::uint32_t context = env_u32("NINFER_QSA_PPL_CONTEXT", 65536);
    const char* text_env = std::getenv("NINFER_QSA_PPL_TEXT");
    const std::string text_path = text_env != nullptr && *text_env != '\0'
                                      ? text_env
                                      : "/run/media/cz/Files3/temp_script/qsa_64k_matrix/wikitext-00-01.txt";
    std::ifstream in(text_path, std::ios::binary);
    if (!in) { return check(false, "cannot open diag text file"); }
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    ninfer::EngineOptions options = qsa_options(
        artifact, stream ? ninfer::ContextCacheMode::Qsa : ninfer::ContextCacheMode::Hybrid,
        stream, 1, context, context, 1024, stream ? std::optional<std::uint32_t>{kv_resident}
                                                 : std::optional<std::uint32_t>{0},
        stream ? std::optional<std::size_t>{std::size_t{1} << 30} : std::optional<std::size_t>{},
        lookahead, ninfer::KvCacheStorage::BFloat16);
    options.enable_vision = false;
    options.cuda_graph_mode = ninfer::CudaGraphMode::Off;
    options.qsa_prefill = false; // dense prefill: teacher identical to dense-prefill reference teacher
    options.qsa_top_blocks = 512;
    ninfer::Engine engine(std::move(options));
    const std::vector<ninfer::TokenId> tokens = engine.tokenize_text(text);
    if (tokens.size() < context) { return check(false, "diag text shorter than window"); }
    const std::vector<ninfer::TokenId> window(tokens.begin(), tokens.begin() + context);
    ninfer::RequestOptions req = greedy(4, false, false);
    const ninfer::GenerationResult out =
        engine.generate(engine.prepare_tokens(window, true, false, true), req);
    std::cout << "stream-diag-prefill ok prompt=" << out.prompt.prompt_tokens
              << " reused=" << out.reused_prompt_tokens
              << " gen=" << out.generated_token_ids.size() << '\n';
    return 0;
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_TEST_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "skip: NINFER_TEST_ARTIFACT is not set\n";
        return 77;
    }
    ninfer::KvCacheStorage kv_dtype = ninfer::KvCacheStorage::Int8Group64;
    if (const char* kv = std::getenv("NINFER_QSA_KV_DTYPE"); kv != nullptr && *kv != '\0') {
        if (std::string_view(kv) == "bf16") {
            kv_dtype = ninfer::KvCacheStorage::BFloat16;
        } else if (std::string_view(kv) != "int8") {
            std::cerr << "unknown NINFER_QSA_KV_DTYPE " << kv << '\n';
            return 1;
        }
    }
    const std::uint32_t lookahead = env_u32("NINFER_QSA_LOOKAHEAD", 0);
    if (lookahead != 0 && lookahead != 4 && lookahead != 8) {
        std::cerr << "NINFER_QSA_LOOKAHEAD must be 0, 4 or 8\n";
        return 1;
    }
    const char* selected = std::getenv("NINFER_QSA_REAL_SCENARIO");
    const std::string_view scenario =
        selected != nullptr && *selected != '\0' ? selected : "all";
    const bool all = scenario == "all";

    int failures = 0;
    try {
        if (all || scenario == "chunk") { failures += scenario_chunk(artifact, lookahead, kv_dtype); }
        if (all || scenario == "hybrid-taps") {
            failures += scenario_hybrid_taps(artifact, lookahead, kv_dtype);
        }
        if (all || scenario == "stream-store") {
            failures += scenario_stream_store(artifact, lookahead, kv_dtype);
        }
        if (all || scenario == "stream-cleanup") {
            failures += scenario_stream_cleanup(artifact, lookahead, kv_dtype);
        }
        if (all || scenario == "stream-whole-resume") {
            failures += scenario_stream_whole_resume(artifact, lookahead, kv_dtype);
        }
        if (all || scenario == "branches-hybrid") {
            failures += scenario_branches(artifact, ninfer::ContextCacheMode::Hybrid, lookahead,
                                          kv_dtype);
        }
        if (all || scenario == "branches-stream") {
            failures += scenario_branches(artifact, ninfer::ContextCacheMode::Qsa, lookahead,
                                          kv_dtype);
        }
    } catch (const std::exception& error) {
        std::cerr << "QSA real scenario threw: " << error.what() << '\n';
        return 1;
    }
    if (scenario == "stream-ppl") {
        try {
            return scenario_stream_ppl(artifact, lookahead) == 0 ? 0 : 1;
        } catch (const std::exception& error) {
            std::cerr << "stream-ppl scenario threw: " << error.what() << '\n';
            return 1;
        }
    }
    if (scenario == "stream-diag-prefill") {
        try {
            return scenario_stream_diag_prefill(artifact, lookahead) == 0 ? 0 : 1;
        } catch (const std::exception& error) {
            std::cerr << "stream-diag-prefill threw: " << error.what() << '\n';
            return 1;
        }
    }
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
