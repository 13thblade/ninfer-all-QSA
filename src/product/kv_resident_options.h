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
    "  --kv-resident N|all|auto      Qwen3.8-Flash-Next, or Qwen3.8-27B with\n"
    "                                --qwen38-27b-qsa: positions of each sparse-\n"
    "                                attention layer's KV a sequence keeps on the GPU;\n"
    "                                a longer context keeps that KV in pinned RAM and\n"
    "                                the GPU the blocks it reads, freeing memory for\n"
    "                                experts (auto: 32768 with host or disk experts,\n"
    "                                all with device experts). QSA needs one device\n"
    "                                and a verification window <= 15 drafts\n";

// Applies `option` when it is --kv-resident, taking its argument from `value()`; false leaves it
// to the caller.
template <class Value>
bool parse_kv_resident_option(std::string_view option, std::optional<std::uint32_t>& out,
                              Value&& value) {
    if (option != "--kv-resident") { return false; }
    const std::string text(value());
    if (text == "all" || text == "0") {
        out = 0; // "0" and "all" both mean: keep every position resident (no streaming)
    } else if (text == "auto") {
        out.reset();
    } else {
        std::uint32_t positions = 0;
        const auto [end, error] =
            std::from_chars(text.data(), text.data() + text.size(), positions);
        if (error != std::errc{} || end != text.data() + text.size()) {
            throw std::invalid_argument("--kv-resident takes a position count (0 or all keep "
                                        "every position resident), or auto");
        }
        out = positions;
    }
    return true;
}


// --hostKV-resident, the SSD KV tier of the QSA sparse branch (Qwen3.8-27B only): the pinned
// host hot-pool size per (lane, layer>=1) in front of the per-layer SSD files.
inline constexpr const char* kHostKvResidentHelp =
    "  --hostKV-resident N|auto      Qwen3.8-27B with --qwen38-27b-qsa and a\n"
    "                                streaming --kv-resident: pinned host hot-pool\n"
    "                                size per lane and layer for L07+ whose KV lives\n"
    "                                in SSD files on the system disk (auto: 32768;\n"
    "                                0 keeps the SSD tier off; BF16 KV only)\n"
    "  --kv-ssd-dir PATH             directory of the SSD KV files\n"
    "                                (default /var/tmp/ninfer-kv-ssd)\n";

template <class Value>
bool parse_host_kv_resident_option(std::string_view option, std::uint32_t& out, Value&& value) {
    if (option != "--hostKV-resident" && option != "--host-kv-resident") { return false; }
    const std::string text(value());
    if (text == "auto") {
        out = 32768;
    } else if (text == "0" || text == "off") {
        out = 0;
    } else {
        std::uint32_t positions = 0;
        const auto [end, error] =
            std::from_chars(text.data(), text.data() + text.size(), positions);
        if (error != std::errc{} || end != text.data() + text.size()) {
            throw std::invalid_argument(
                "--hostKV-resident takes a position count (0 keeps the SSD tier off), or auto");
        }
        out = positions;
    }
    return true;
}

template <class Value>
bool parse_kv_ssd_dir_option(std::string_view option, std::string& out, Value&& value) {
    if (option != "--kv-ssd-dir") { return false; }
    out = std::string(value());
    if (out.empty()) { throw std::invalid_argument("--kv-ssd-dir needs a directory path"); }
    return true;
}

} // namespace ninfer::product
