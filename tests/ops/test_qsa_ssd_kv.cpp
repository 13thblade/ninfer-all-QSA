// Exact host oracles for the SSD selection collector and both BF16 append routes.
#include "core/device_buffer.h"
#include "core/device_launch.h"
#include "core/pinned_memory.h"
#include "ops/qsa_ssd_kv/ssd_kv_internal.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::DeviceBuffer;
using ninfer::DType;
using ninfer::KvCacheStorage;
using ninfer::PagedKVLayerView;
using ninfer::PinnedHostBuffer;
using ninfer::Tensor;
using ninfer::ops::QsaSsdHotMap;
using ninfer::ops::QsaSsdRecordLayout;
using namespace ninfer::ops;
using namespace ninfer::ops::qsa_ssd_detail;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class T>
DeviceBuffer upload(const std::vector<T>& values) {
    DeviceBuffer result(values.size() * sizeof(T));
    CUDA_CHECK(cudaMemcpy(result.p, values.data(), result.bytes, cudaMemcpyHostToDevice));
    return result;
}

void check_collect(int tokens, int stride, int first, bool overflow) {
    std::vector<int> selected(static_cast<std::size_t>(tokens) * stride);
    std::vector<int> counts(tokens);
    std::mt19937 random(static_cast<unsigned int>(tokens * 97 + stride * 11 + first));
    for (int q = 0; q < tokens; ++q) {
        counts[q] = 1 + (q * 7) % stride;
        for (int i = 0; i < stride; ++i) {
            selected[static_cast<std::size_t>(q) * stride + i] =
                q == 0 && i == 0 ? first : static_cast<int>(random() % 96);
        }
    }
    std::vector<int> expected;
    const int low = first >> 2;
    const int high = (first + tokens - 1) >> 2;
    for (int q = 0; q < tokens; ++q) {
        for (int i = 0; i < counts[q]; ++i) {
            const int b = selected[static_cast<std::size_t>(q) * stride + i];
            if (b < low || b > high) { expected.push_back(b); }
        }
    }
    const int capacity = overflow ? std::max(0, static_cast<int>(expected.size()) - 1)
                                  : static_cast<int>(expected.size());
    PinnedHostBuffer mailbox(kRequestHeaderBytes + (capacity + 4) * sizeof(int));
    std::memset(mailbox.data(), 0, kRequestHeaderBytes + (capacity + 4) * sizeof(int));
    auto* slot = static_cast<RequestSlot*>(mailbox.data());
    auto* guard = reinterpret_cast<int*>(static_cast<unsigned char*>(mailbox.data()) +
                                        kRequestHeaderBytes + capacity * sizeof(int));
    std::fill(guard, guard + 4, 0x13572468);
    DeviceBuffer selected_device = upload(selected);
    DeviceBuffer counts_device = upload(counts);
    DeviceBuffer first_device = upload(std::vector<int>{first});
    launch_collect(selected_device.p, counts_device.p, first_device.p, tokens, stride, slot,
                   capacity, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    require(slot->state == 2, "collect did not publish its mailbox");
    require(slot->first == first, "collect changed the first position");
    require(slot->count == static_cast<std::uint32_t>(std::min<std::size_t>(expected.size(), capacity)),
            "collect count differs from the CPU oracle");
    require(slot->error == (expected.size() > static_cast<std::size_t>(capacity) ? 1 : 0),
            "collect overflow status differs from the CPU oracle");
    require(std::all_of(guard, guard + 4, [](int value) { return value == 0x13572468; }),
            "collect wrote past the mailbox capacity");
    std::vector<int> actual(slot->ids, slot->ids + slot->count);
    std::sort(actual.begin(), actual.end());
    std::sort(expected.begin(), expected.end());
    if (overflow) {
        require(std::includes(expected.begin(), expected.end(), actual.begin(), actual.end()),
                "collect overflow ids are not a subset of the CPU oracle");
    } else {
        require(actual == expected, "collect ids differ from the CPU oracle");
    }
}

struct Reference {
    int blocks = 0;
    int slots = 0;
    int flush_capacity = 0;
    QsaSsdRecordLayout layout{};
    std::vector<int> table, slot_block, slot_prev, slot_next, free_slots;
    std::vector<std::uint32_t> slot_dirty, slot_complete, slot_high, slot_gen, slot_ref, slot_busy,
        slot_visited;
    std::array<int, kQsaSsdControlWords> control{};
    std::vector<std::uint32_t> flush_entries;
    std::vector<unsigned char> hot;

    Reference(int block_count, int slot_count, int flush_count, QsaSsdRecordLayout record_layout)
        : blocks(block_count), slots(slot_count), flush_capacity(flush_count), layout(record_layout),
          table(blocks, -1), slot_block(slots, -1), slot_prev(slots, -1), slot_next(slots, -1),
          free_slots(slots), slot_dirty(slots), slot_complete(slots), slot_high(slots),
          slot_gen(slots), slot_ref(slots), slot_busy(slots), slot_visited(slots),
          flush_entries(static_cast<std::size_t>(flush_count) * 3),
          hot(static_cast<std::size_t>(slots) * layout.record_bytes, 0xA5) {
        std::iota(free_slots.begin(), free_slots.end(), 0);
        control[kQsaSsdFreeCount] = slots;
        control[kQsaSsdFrontierBlock] = -1;
        control[kQsaSsdSieveHead] = -1;
        control[kQsaSsdSieveTail] = -1;
        control[kQsaSsdSieveHand] = -1;
    }

    std::vector<int> reserve(int tokens) {
        const int needed = (tokens + 3) / 4 + 1;
        const int fc = control[kQsaSsdFreeCount] - needed;
        require(fc >= 0, "test hot pool is too small");
        std::vector<int> reserved(free_slots.begin() + fc, free_slots.begin() + fc + needed);
        control[kQsaSsdFreeCount] = fc;
        return reserved;
    }

    void append(const std::vector<int>& positions, const std::vector<unsigned char>& k,
                const std::vector<unsigned char>& v, const std::vector<int>& reserved) {
        const int tokens = static_cast<int>(positions.size());
        int next_reserved = 0;
        std::vector<int> token_slots(tokens);
        for (int i = 0; i < tokens;) {
            const int b = positions[i] >> 2;
            int end = i + 1;
            while (end < tokens && (positions[end] >> 2) == b) { ++end; }
            const std::uint32_t first_off = static_cast<std::uint32_t>(positions[i] & 3);
            const std::uint32_t last_off = static_cast<std::uint32_t>(positions[end - 1] & 3);
            int slot = table[b];
            if (slot < 0) {
                require(first_off == 0, "test unexpectedly appends into a missing partial block");
                require(next_reserved < static_cast<int>(reserved.size()), "test reserve underflow");
                slot = reserved[next_reserved++];
                slot_block[slot] = b;
                slot_dirty[slot] = 1;
                slot_complete[slot] = 0;
                slot_high[slot] = last_off;
                slot_busy[slot] = 1;
                ++slot_gen[slot];
                table[b] = slot;
                slot_visited[slot] = 0;
                slot_prev[slot] = -1;
                const int head = control[kQsaSsdSieveHead];
                slot_next[slot] = head;
                if (head >= 0) {
                    slot_prev[head] = slot;
                } else {
                    control[kQsaSsdSieveTail] = slot;
                }
                control[kQsaSsdSieveHead] = slot;
                control[kQsaSsdFrontierBlock] = std::max(control[kQsaSsdFrontierBlock], b);
            } else {
                slot_dirty[slot] = 1;
                slot_busy[slot] = 1;
                ++slot_gen[slot];
                slot_visited[slot] = 1;
                slot_high[slot] = std::max(slot_high[slot], last_off);
            }
            for (int j = i; j < end; ++j) {
                token_slots[j] = slot;
                const std::uint32_t off = static_cast<std::uint32_t>(positions[j] & 3);
                const int heads = static_cast<int>(layout.heads);
                for (int h = 0; h < heads; ++h) {
                    const std::size_t src = static_cast<std::size_t>(h + heads * j) * 256 * 2;
                    const std::size_t dst = static_cast<std::size_t>(slot) * layout.record_bytes +
                                            static_cast<std::size_t>(h * 4 + off) * 512;
                    std::memcpy(hot.data() + layout.plane_offset[0] + dst, k.data() + src, 512);
                    std::memcpy(hot.data() + layout.plane_offset[1] + dst, v.data() + src, 512);
                }
            }
            i = end;
        }
        int new_tail = control[kQsaSsdFlushTail];
        const int low = positions.front() >> 2;
        const int high = positions.back() >> 2;
        for (int b = low; b <= high; ++b) {
            const int slot = table[b];
            if (slot >= 0 && slot_high[slot] == 3) {
                ++slot_gen[slot];
                require(new_tail - control[kQsaSsdFlushHead] < flush_capacity,
                        "test flush ring overflow");
                const int at = new_tail % flush_capacity;
                flush_entries[at * 3 + 0] = static_cast<std::uint32_t>(b);
                flush_entries[at * 3 + 1] = static_cast<std::uint32_t>(slot);
                flush_entries[at * 3 + 2] = slot_gen[slot];
                ++new_tail;
            }
        }
        for (int b = low; b <= high; ++b) {
            const int slot = table[b];
            if (slot >= 0) { slot_busy[slot] = 0; }
        }
        int fc = control[kQsaSsdFreeCount];
        for (int i = next_reserved; i < static_cast<int>(reserved.size()); ++i) {
            free_slots[fc++] = reserved[i];
        }
        control[kQsaSsdFreeCount] = fc;
        control[kQsaSsdFlushTail] = new_tail;
    }
};

struct AppendFixture {
    QsaSsdHotMap map{};
    QsaSsdRecordLayout layout{};
    PinnedHostBuffer map_memory;
    PinnedHostBuffer hot;
    PinnedHostBuffer reserved;
    PinnedHostBuffer token_slots;
    Reference reference;

    explicit AppendFixture(int tokens)
        : layout{2, 2, {0, 4096, 0, 0}, {4096, 4096, 0, 0}, {512, 512, 0, 0}, 8192},
          map_memory(qsa_ssd_hot_map_bytes(tokens, tokens + 8, 2048)),
          hot(static_cast<std::size_t>(tokens + 8) * layout.record_bytes), reserved(257 * sizeof(int)),
          token_slots((kAppendBatchTokens + 1) * sizeof(int)),
          reference(tokens, tokens + 8, 2048, layout) {
        const int slots = tokens + 8;
        std::memset(map_memory.data(), 0, qsa_ssd_hot_map_bytes(tokens, slots, 2048));
        map = qsa_ssd_hot_map(map_memory.data(), tokens, slots, 2048);
        std::memcpy(map.table, reference.table.data(), tokens * sizeof(int));
        std::memcpy(map.slot_block, reference.slot_block.data(), slots * sizeof(int));
        std::memcpy(map.slot_prev, reference.slot_prev.data(), slots * sizeof(int));
        std::memcpy(map.slot_next, reference.slot_next.data(), slots * sizeof(int));
        std::memcpy(map.free_slots, reference.free_slots.data(), slots * sizeof(int));
        std::memcpy(map.control, reference.control.data(), sizeof(reference.control));
        std::memset(hot.data(), 0xA5, reference.hot.size());
        std::memset(reserved.data(), 0, 257 * sizeof(int));
        std::memset(token_slots.data(), 0, (kAppendBatchTokens + 1) * sizeof(int));
    }

    void run(const std::vector<int>& positions, const std::vector<unsigned char>& k,
             const std::vector<unsigned char>& v, bool wide) {
        DeviceBuffer k_device = upload(k);
        DeviceBuffer v_device = upload(v);
        DeviceBuffer positions_device = upload(positions);
        const auto host_reserved = reference.reserve(static_cast<int>(positions.size()));
        map.control[kQsaSsdFreeCount] = reference.control[kQsaSsdFreeCount];
        std::memcpy(reserved.data(), host_reserved.data(), host_reserved.size() * sizeof(int));
        if (wide) {
            launch_append_bf16_wide(k_device.p, v_device.p, positions_device.p,
                                    static_cast<int>(positions.size()), map, layout,
                                    static_cast<unsigned char*>(hot.data()),
                                    static_cast<const int*>(reserved.data()),
                                    static_cast<int>(host_reserved.size()),
                                    static_cast<int*>(token_slots.data()), nullptr);
        } else {
            launch_append_bf16(k_device.p, v_device.p, positions_device.p,
                               static_cast<int>(positions.size()), map, layout,
                               static_cast<unsigned char*>(hot.data()),
                               static_cast<const int*>(reserved.data()),
                               static_cast<int>(host_reserved.size()), nullptr);
        }
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        reference.append(positions, k, v, host_reserved);
        check();
    }

    template <class T>
    void equal(const T* actual, const std::vector<T>& expected, const std::string& name) {
        require(std::memcmp(actual, expected.data(), expected.size() * sizeof(T)) == 0,
                "append " + name + " differs from the CPU oracle");
    }

    void check() {
        equal(map.table, reference.table, "table");
        equal(map.slot_block, reference.slot_block, "slot_block");
        equal(map.slot_dirty, reference.slot_dirty, "slot_dirty");
        equal(map.slot_complete, reference.slot_complete, "slot_complete");
        equal(map.slot_high, reference.slot_high, "slot_high");
        equal(map.slot_gen, reference.slot_gen, "slot_gen");
        equal(map.slot_ref, reference.slot_ref, "slot_ref");
        equal(map.slot_busy, reference.slot_busy, "slot_busy");
        equal(map.slot_visited, reference.slot_visited, "slot_visited");
        equal(map.slot_prev, reference.slot_prev, "slot_prev");
        equal(map.slot_next, reference.slot_next, "slot_next");
        equal(map.free_slots, reference.free_slots, "free_slots");
        if (std::memcmp(map.control, reference.control.data(), sizeof(reference.control)) != 0) {
            for (std::size_t i = 0; i < reference.control.size(); ++i) {
                if (map.control[i] != reference.control[i]) {
                    std::cerr << "control[" << i << "] actual=" << map.control[i]
                              << " expected=" << reference.control[i] << '\n';
                }
            }
        }
        require(std::memcmp(map.control, reference.control.data(), sizeof(reference.control)) == 0,
                "append control differs from the CPU oracle");
        equal(map.flush_entries, reference.flush_entries, "flush_entries");
        require(std::memcmp(hot.data(), reference.hot.data(), reference.hot.size()) == 0,
                "append K/V bytes differ from the CPU oracle");
    }
};

void check_append(int tokens, bool wide, int first_position = 0) {
    try {
        AppendFixture fixture(tokens + 8);
        std::mt19937 random(static_cast<unsigned int>(tokens * 31 + wide));
        std::vector<int> positions(tokens);
        std::iota(positions.begin(), positions.end(), first_position);
        const std::size_t bytes = static_cast<std::size_t>(tokens) * 2 * 256 * 2;
        std::vector<unsigned char> k(bytes), v(bytes);
        for (std::size_t i = 0; i < bytes; ++i) {
            k[i] = static_cast<unsigned char>(random());
            v[i] = static_cast<unsigned char>(random());
        }
        if (first_position % 4 != 0) {
            const std::vector<int> warm{0, 1, 2, 3};
            fixture.run(warm, k, v, wide);
        }
        fixture.run(positions, k, v, wide);
        const int rewrite_tokens = std::min(12, tokens);
        positions.resize(rewrite_tokens);
        std::iota(positions.begin(), positions.end(), first_position + tokens - rewrite_tokens / 2);
        for (std::size_t i = 0; i < bytes; ++i) {
            k[i] = static_cast<unsigned char>(random());
            v[i] = static_cast<unsigned char>(random());
        }
        k.resize(static_cast<std::size_t>(rewrite_tokens) * 2 * 256 * 2);
        v.resize(k.size());
        fixture.run(positions, k, v, wide);
    } catch (const std::exception&) {
        std::cerr << "append case tokens=" << tokens << " wide=" << wide << '\n';
        throw;
    }
}

#if defined(__linux__)
void check_gpu_gather() {
    const std::filesystem::path directory =
        std::filesystem::path("/var/tmp") /
        ("ninfer_qsa_gpu_gather_" + std::to_string(std::random_device{}()));
    struct DirectoryGuard {
        std::filesystem::path path;
        ~DirectoryGuard() {
            std::error_code error;
            std::filesystem::remove_all(path, error);
        }
    } guard{directory};

    constexpr int tokens = 32832; // 67,368,960 bytes: one block past the 64 MiB read slot
    const int pages = (tokens + 63) / 64;
    std::vector<int> identity_host(pages);
    std::iota(identity_host.begin(), identity_host.end(), 0);
    DeviceBuffer identity = upload(identity_host);
    DeviceBuffer pool_memory(2 * 4 * 2 * 256 * sizeof(std::uint16_t));
    PagedKVLayerView pool{};
    pool.k_pages = Tensor(pool_memory.p, DType::BF16, {256, 4, 2, 1});
    pool.v_pages = Tensor(pool_memory.p, DType::BF16, {256, 4, 2, 1});
    pool.head_dim = 256;
    pool.num_kv_heads = 2;
    pool.storage = KvCacheStorage::BFloat16;
    QsaSsdTier::Config config;
    config.lanes = 1;
    config.layers = 2;
    config.capacity = tokens;
    config.host_resident_positions = 128;
    config.pages = pages;
    config.heads = 2;
    config.block_budget = 4;
    config.max_tokens = 1;
    config.directory = directory.string();
    config.identity = Tensor(identity.p, DType::I32, {pages});
    config.pool_template = pool;
    std::uint64_t staging_bytes = 0;
    (void)QsaSsdTier::pinned_bytes(config, &staging_bytes);
    require(staging_bytes == 2 * ((64ULL << 20) + pages * 16 * sizeof(void*)),
            "pinned byte budget does not include the bounded gather read slots");
    QsaSsdTier tier(config, {QsaSsdTier::LayerInit{0, 1, pool}});

    DeviceBuffer destination_k(pages * 64 * 2 * 256 * sizeof(std::uint16_t));
    DeviceBuffer destination_v(destination_k.bytes);
    PagedKVLayerView destination{};
    destination.k_pages = Tensor(destination_k.p, DType::BF16, {256, 64, 2, pages});
    destination.v_pages = Tensor(destination_v.p, DType::BF16, {256, 64, 2, pages});
    std::vector<int> positions(tokens);
    std::iota(positions.begin(), positions.end(), 0);
    DeviceBuffer position_device = upload(positions);
    const Tensor position_tensor(position_device.p, DType::I32, {tokens});

    for (int call = 0; call < 2; ++call) {
        const int changed = call == 0 ? tokens : 4;
        std::vector<unsigned char> k(tokens * 2 * 256 * sizeof(std::uint16_t), 0), v(k.size(), 0);
        for (int t = 0; t < changed; ++t) {
            for (int h = 0; h < 2; ++h) {
                for (int d = 0; d < 256; ++d) {
                    const std::size_t at = (static_cast<std::size_t>(h + 2 * t) * 256 + d) * 2;
                    k[at] = static_cast<unsigned char>(t * 17 + h * 31 + d * 3 + call);
                    k[at + 1] = static_cast<unsigned char>(t * 7 + d + call);
                    v[at] = static_cast<unsigned char>(t * 29 + h * 11 + d * 5 + call);
                    v[at + 1] = static_cast<unsigned char>(t * 13 + d + call);
                }
            }
        }
        DeviceBuffer k_device = upload(k);
        DeviceBuffer v_device = upload(v);
        const Tensor k_tensor(k_device.p, DType::BF16, {256, 2, tokens});
        const Tensor v_tensor(v_device.p, DType::BF16, {256, 2, tokens});
        tier.append(k_tensor.slice(2, 0, changed), v_tensor.slice(2, 0, changed),
                    position_tensor.slice(0, 0, changed), 0, 1, nullptr, true);
        tier.gather_history(0, 1, tokens, destination, nullptr);
        std::vector<unsigned char> actual_k(destination_k.bytes), actual_v(destination_v.bytes);
        CUDA_CHECK(cudaMemcpy(actual_k.data(), destination_k.p, actual_k.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(actual_v.data(), destination_v.p, actual_v.size(), cudaMemcpyDeviceToHost));
        for (int t = 0; t < changed; ++t) {
            for (int h = 0; h < 2; ++h) {
                for (int d = 0; d < 256; ++d) {
                    const std::size_t at = (static_cast<std::size_t>(h + 2 * t) * 256 + d) * 2;
                    const std::size_t dst =
                        (static_cast<std::size_t>(t / 64 * 2 + h) * 64 * 256 + (t % 64) * 256 + d) * 2;
                    if (actual_k[dst] != k[at] || actual_k[dst + 1] != k[at + 1] ||
                        actual_v[dst] != v[at] || actual_v[dst + 1] != v[at + 1]) {
                        std::cerr << "gather mismatch t=" << t << " h=" << h << " d=" << d
                                  << " actual=" << int(actual_k[dst]) << "," << int(actual_k[dst + 1])
                                  << " expected=" << int(k[at]) << "," << int(k[at + 1]) << '\n';
                        throw std::runtime_error("GPU gather bytes differ from the CPU oracle");
                    }
                }
            }
        }
    }
}
#endif

int run() {
    for (const auto& args : std::array<std::array<int, 3>, 4>{{{{1, 7, 16}}, {{4, 13, 20}},
                                                               {{16, 17, 32}}, {{16, 64, 7}}}}) {
        check_collect(args[0], args[1], args[2], false);
        check_collect(args[0], args[1], args[2], true);
    }
    for (const int tokens : {1, 16, 17, 68, 257}) {
        check_append(tokens, tokens > kAppendNarrowTokens);
    }
    check_append(68, false);
    check_append(16, true);
    check_append(1023, true, 1);
#if defined(__linux__)
    check_gpu_gather();
#endif
    std::cout << "QSA SSD collect, append and GPU gather checks PASS\n";
    return 0;
}

} // namespace

int main() {
    try { return run(); }
    catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
