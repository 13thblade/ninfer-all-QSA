#pragma once

// --qsa-top-blocks, which ninfer, ninfer-serve and ninfer-perplexity share: how many history
// blocks (four tokens each) each Qwen3.8-27B QSA query may look back over. The flag counts
// blocks so that it speaks the indexer's own unit and needs no conversion at the boundary.

#include "ninfer/ops/qsa_budget.h"

#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace ninfer::product {

// The help lines, in the 32-column layout of ninfer's and ninfer-serve's help.
inline constexpr const char* kQsaTopBlocksHelp =
    "  --qsa-top-blocks N            Qwen3.8-27B with --qwen38-27b-qsa: history blocks\n"
    "                                (4 tokens each) each QSA query selects, 1 to 65536;\n"
    "                                default 0 uses the artifact's budget (512)\n";

inline constexpr const char* kQsaLookaheadHelp =
    "  --qsa-lookahead off|l-4|l-8   Qwen3.8-27B with --qwen38-27b-qsa: compute the block\n"
    "                                selection 4 (l-4) or 8 (l-8) QSA layers ahead and\n"
    "                                overlap its use with intervening layers (with l-8, L03\n"
    "                                and L07 compute their own selection in place). Off by\n"
    "                                default\n";

// Applies `option` when it is --qsa-top-blocks, taking its argument from `value()`; false
// leaves it to the caller. The engine refuses the flag without --qwen38-27b-qsa.
template <class Value>
bool parse_qsa_top_blocks_option(std::string_view option, std::uint32_t& out, Value&& value) {
    if (option != "--qsa-top-blocks") { return false; }
    const std::string text(value());
    std::uint32_t blocks = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), blocks);
    constexpr std::uint32_t kMaxBlocks = static_cast<std::uint32_t>(ops::kQsaTopBlocksMax);
    if (error != std::errc{} || end != text.data() + text.size() || blocks > kMaxBlocks) {
        throw std::invalid_argument(
            "--qsa-top-blocks takes a block count, at most " + std::to_string(kMaxBlocks) +
            " (each block is 4 tokens)");
    }
    out = blocks;
    return true;
}


// Parses --qsa-lookahead off|0|l-4|4|l-8|8 into 0, 4 or 8. The engine refuses non-zero values
// without --qwen38-27b-qsa.
template <class Value>
bool parse_qsa_lookahead_option(std::string_view option, std::uint32_t& out, Value&& value) {
    if (option != "--qsa-lookahead") { return false; }
    const std::string text(value());
    if (text == "off" || text == "0") {
        out = 0;
    } else if (text == "l-4" || text == "4") {
        out = 4;
    } else if (text == "l-8" || text == "8") {
        out = 8;
    } else {
        throw std::invalid_argument("--qsa-lookahead takes off, l-4 or l-8 (0, 4 or 8)");
    }
    return true;
}

} // namespace ninfer::product
