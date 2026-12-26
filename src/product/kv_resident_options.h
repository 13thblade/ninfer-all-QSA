#pragma once

// --kv-resident, which ninfer, ninfer-serve and ninfer-perplexity share: how much of each
// Qwen3.8-Flash-Next sparse-attention layer's KV stays in device memory.

#include <charconv>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace ninfer::product {

// The help lines, in the 32-column layout of ninfer's and ninfer-serve's help.
inline constexpr const char* kKvResidentHelp =
    "  --kv-resident N|all|auto      Qwen4/Flash-Next, or Qwen3.8-27B with --qwen38-27b-qsa: positions\n"
    "                                of each sparse-attention layer's KV kept on the GPU. For\n"
    "                                QSA-27B, N > 0 selects RAM KV streaming (pinned host KV is\n"
    "                                authoritative, max-concurrency <= 32, window must fit\n"
    "                                --max-context); 0 or all disables streaming. Flash-Next:\n"
    "                                auto defaults to 32768 with host/disk experts, all with\n"
    "                                TP or sealed KV, auto-fit with device experts)\n";

// Applies `option` when it is --kv-resident, taking its argument from `value()`; false leaves it
// to the caller.
template <class Value>
bool parse_kv_resident_option(std::string_view option, std::optional<std::uint32_t>& out,
                              Value&& value) {
    if (option != "--kv-resident") { return false; }
    const std::string text(value());
    if (text == "all" || text == "0") {
        out = 0;
    } else if (text == "auto") {
        out.reset();
    } else {
        std::uint32_t positions = 0;
        const auto [end, error] =
            std::from_chars(text.data(), text.data() + text.size(), positions);
        if (error != std::errc{} || end != text.data() + text.size() || positions == 0) {
            throw std::invalid_argument("--kv-resident takes a position count (0 or all keep "
                                        "every position resident), or auto");
        }
        out = positions;
    }
    return true;
}

} // namespace ninfer::product
