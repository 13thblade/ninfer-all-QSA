// The QSA SSD tier's host side: pinned hot pools, CLOCK residency maps, one I/O worker thread
// that turns prefetch requests into O_DIRECT reads and drains the flush rings to the SSD files.
#include "ninfer/ops/qsa_ssd_kv.h"

#include "core/device_launch.h"
#include "core/file_read_queue.h"
#include "core/pinned_memory.h"
#include "ops/qsa_ssd_kv/ssd_kv_internal.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#if defined(__linux__)
#    include <cerrno>
#    include <fcntl.h>
#    include <sys/stat.h>
#    include <sys/statfs.h>
#    include <sys/vfs.h>
#    include <unistd.h>
#else
#    include <fcntl.h>
#    include <sys/stat.h>
#endif

namespace ninfer::ops {
namespace {

using qsa_ssd_detail::kRequestHeaderBytes;
using qsa_ssd_detail::kRequestSlots;
using qsa_ssd_detail::RequestSlot;

constexpr std::int32_t kFlushCapacity   = 32768;
constexpr std::size_t kAlign            = 256;
constexpr std::size_t kFileReadDepth    = 128;
constexpr int kAppendBatchTokens        = 64;
constexpr int kReservedSlots            = 32; // >= ceil(kAppendBatchTokens / 4) + 1
constexpr int kEvictGuardBlocks         = 8;  // last blocks (speculative drafts) stay resident
constexpr std::uint32_t kMinHostPositions = 128;
constexpr std::uint32_t kNoRefRound       = 0xFFFFFFFFu;
bool ssd_debug() {
    static const bool on = std::getenv("NINFER_QSA_SSD_DEBUG") != nullptr;
    return on;
}

std::size_t align_up(std::size_t bytes, std::size_t align) {
    return (bytes + align - 1) / align * align;
}

int load_acquire(const std::int32_t* p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
void store_release(std::int32_t* p, int v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
std::uint32_t load_acquire_u(const std::uint32_t* p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
void store_release_u(std::uint32_t* p, std::uint32_t v) {
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
}

bool pread_all(int fd, void* dst, std::size_t bytes, std::uint64_t offset) {
    auto* out = static_cast<unsigned char*>(dst);
    std::size_t have = 0;
    while (have < bytes) {
#if defined(__linux__)
        const ssize_t n = ::pread(fd, out + have, bytes - have,
                                  static_cast<off_t>(offset + have));
#else
        const ssize_t n = -1;
#endif
        if (n < 0) {
            if (errno == EINTR) { continue; }
            return false;
        }
        if (n == 0) { return false; }
        have += static_cast<std::size_t>(n);
    }
    return true;
}

bool pwrite_all(int fd, const void* src, std::size_t bytes, std::uint64_t offset) {
    const auto* in = static_cast<const unsigned char*>(src);
    std::size_t have = 0;
    while (have < bytes) {
#if defined(__linux__)
        const ssize_t n = ::pwrite(fd, in + have, bytes - have,
                                   static_cast<off_t>(offset + have));
#else
        const ssize_t n = -1;
#endif
        if (n < 0) {
            if (errno == EINTR) { continue; }
            return false;
        }
        if (n == 0) { return false; }
        have += static_cast<std::size_t>(n);
    }
    return true;
}

} // namespace

std::size_t qsa_ssd_hot_map_bytes(std::int32_t blocks, std::int32_t slots,
                                  std::int32_t flush_capacity) {
    if (blocks <= 0 || slots <= 0 || flush_capacity <= 0) {
        throw std::invalid_argument("qsa_ssd_hot_map: blocks, slots and flush capacity must be positive");
    }
    const auto words = [](std::int64_t n) { return align_up(static_cast<std::size_t>(n) * 4, kAlign); };
    return words(blocks) + 8 * words(slots) + words(kQsaSsdControlWords) +
           words(static_cast<std::int64_t>(flush_capacity) * 3);
}

QsaSsdHotMap qsa_ssd_hot_map(void* memory, std::int32_t blocks, std::int32_t slots,
                             std::int32_t flush_capacity) {
    if (memory == nullptr) { throw std::invalid_argument("qsa_ssd_hot_map: null memory"); }
    auto* at = static_cast<unsigned char*>(memory);
    const auto take = [&](std::int64_t n) {
        auto* p = reinterpret_cast<std::uint32_t*>(at);
        at += align_up(static_cast<std::size_t>(n) * 4, kAlign);
        return p;
    };
    QsaSsdHotMap map;
    map.blocks         = blocks;
    map.slots          = slots;
    map.flush_capacity = flush_capacity;
    map.table          = reinterpret_cast<std::int32_t*>(take(blocks));
    map.slot_block     = reinterpret_cast<std::int32_t*>(take(slots));
    map.slot_dirty     = take(slots);
    map.slot_complete  = take(slots);
    map.slot_high      = take(slots);
    map.slot_gen       = take(slots);
    map.slot_ref       = take(slots);
    map.slot_busy      = take(slots);
    map.free_slots     = reinterpret_cast<std::int32_t*>(take(slots));
    map.control        = reinterpret_cast<std::int32_t*>(take(kQsaSsdControlWords));
    map.flush_entries  = take(static_cast<std::int64_t>(flush_capacity) * 3);
    (void)qsa_ssd_hot_map_bytes(blocks, slots, flush_capacity);
    return map;
}

QsaSsdRecordLayout qsa_ssd_record_layout(const PagedKVLayerView& pool) {
    if (pool.storage != KvCacheStorage::BFloat16) {
        throw std::invalid_argument(
            "QSA SSD KV offload currently supports --kv-dtype bf16 only; the selected KV storage "
            "has scale planes whose SSD record layout is not implemented yet");
    }
    if (pool.head_dim != 256 || pool.num_kv_heads <= 0 || pool.num_kv_heads > 4) {
        throw std::invalid_argument("QSA SSD KV offload needs D256 KV with 1..4 heads");
    }
    if (pool.k_pages.data == nullptr || pool.v_pages.data == nullptr ||
        pool.k_pages.dtype != DType::BF16 || pool.v_pages.dtype != DType::BF16 ||
        pool.k_pages.ne[0] != 256 || pool.k_pages.ne[1] != kQsaSsdBlockTokens ||
        pool.k_pages.ne[2] != pool.num_kv_heads || pool.v_pages.ne[0] != 256 ||
        pool.v_pages.ne[1] != kQsaSsdBlockTokens || pool.v_pages.ne[2] != pool.num_kv_heads ||
        pool.k_scale_pages.data != nullptr || pool.v_scale_pages.data != nullptr) {
        throw std::invalid_argument("QSA SSD KV offload expects BF16 [256,4,heads,slots] K/V planes");
    }
    QsaSsdRecordLayout layout;
    layout.heads        = static_cast<std::uint32_t>(pool.num_kv_heads);
    layout.plane_count  = 2;
    layout.row_bytes[0] = 256 * static_cast<std::uint32_t>(dtype_size(DType::BF16));
    layout.row_bytes[1] = layout.row_bytes[0];
    layout.plane_bytes[0] = layout.row_bytes[0] * kQsaSsdBlockTokens * layout.heads;
    layout.plane_bytes[1] = layout.plane_bytes[0];
    layout.plane_offset[0] = 0;
    layout.plane_offset[1] = static_cast<std::uint32_t>(
        align_up(layout.plane_bytes[0], kQsaSsdRecordAlign));
    layout.record_bytes = align_up(static_cast<std::uint64_t>(layout.plane_offset[1]) +
                                       layout.plane_bytes[1],
                                   kQsaSsdRecordAlign);
    return layout;
}

namespace {

// Host/device ownership: a layer's map and hot slots are touched by the host only while
// `kernel_busy` is false (host threads serialize with L.mutex). Before an append kernel is
// launched the main thread sets `kernel_busy`, records the launch on the layer's CUDA event,
// and only clears it after the event completes. The worker skips busy layers. This replaces a
// host/device spinlock: PCIe system atomics from the GPU are not atomic against host
// cache-line RMWs on this platform, while single-sided writes with system fences are coherent.
struct Layer {
    std::uint32_t lane  = 0;
    std::uint32_t layer = 0;
    QsaSsdRecordLayout layout;
    PagedKVLayerView pool;
    PinnedHostBuffer* hot_buf = nullptr;
    unsigned char* hot_base   = nullptr;
    QsaSsdHotMap map;
    PinnedHostBuffer* reserve_buf = nullptr;
    std::int32_t* reserved        = nullptr;
    int fd          = -1;
    int file_index  = 0;
    std::string path;
    std::mutex mutex;
    std::int32_t pending_slot = -1; // main thread only
    std::uint64_t flushed_blocks = 0; // under mutex
    cudaEvent_t kernel_event = nullptr;
    std::atomic<bool> kernel_busy{false};
};

void init_hot_map(Layer& layer) {
    auto& m = layer.map;
    std::memset(m.table, 0xFF, static_cast<std::size_t>(m.blocks) * sizeof(std::int32_t));
    std::memset(m.slot_block, 0xFF, static_cast<std::size_t>(m.slots) * sizeof(std::int32_t));
    std::memset(m.slot_dirty, 0, static_cast<std::size_t>(m.slots) * sizeof(std::uint32_t));
    std::memset(m.slot_complete, 0, static_cast<std::size_t>(m.slots) * sizeof(std::uint32_t));
    std::memset(m.slot_high, 0, static_cast<std::size_t>(m.slots) * sizeof(std::uint32_t));
    std::memset(m.slot_gen, 0, static_cast<std::size_t>(m.slots) * sizeof(std::uint32_t));
    // slot_ref starts at 0; the request rounds start at 1 (Round is incremented before use), so
    // the initial slots are unreferenced for every real round. Prefill evictions (no request
    // yet, Round == 0) pass kNoRefRound, which no slot ever carries.
    std::memset(m.slot_ref, 0, static_cast<std::size_t>(m.slots) * sizeof(std::uint32_t));
    std::memset(m.slot_busy, 0, static_cast<std::size_t>(m.slots) * sizeof(std::uint32_t));
    for (std::int32_t i = 0; i < m.slots; ++i) { m.free_slots[i] = i; }
    std::memset(m.control, 0, kQsaSsdControlWords * sizeof(std::int32_t));
    m.control[kQsaSsdFreeCount]     = m.slots;
    m.control[kQsaSsdFrontierBlock] = -1;
    m.control[kQsaSsdError]         = 0;
    m.control[kQsaSsdFlushHead]     = 0;
    m.control[kQsaSsdFlushTail]     = 0;
}

// Free-stack push under L.mutex; only the host pops, so the count needs no CAS.
void push_free_locked(Layer& L, int slot) {
    auto& m = L.map;
    const int fc = m.control[kQsaSsdFreeCount];
    if (fc < 0 || fc >= m.slots) { return; }
    m.free_slots[fc] = slot;
    store_release(&m.control[kQsaSsdFreeCount], fc + 1);
}

} // namespace

struct QsaSsdTier::Impl {
    Config config;
    QsaSsdRecordLayout layout;
    std::uint32_t layers_per_lane = 0;
    std::uint32_t slots           = 0;
    std::uint32_t blocks          = 0;
    std::uint32_t ids_capacity    = 0;
    std::size_t request_slot_bytes = 0;
    bool direct_io                = true;
    std::vector<std::unique_ptr<Layer>> layers;
    std::vector<std::unique_ptr<PinnedHostBuffer>> buffers;
    std::vector<PagedKVLayerView> staging_views;
    std::unique_ptr<PinnedHostBuffer> request_buffer;
    std::unique_ptr<FileReadQueue> read_queue;
    std::vector<std::filesystem::path> paths;
    std::vector<unsigned char> scratch;
    std::thread worker;
    std::atomic<bool> stop{false};
    Stats stats;
    std::mutex stats_mutex;

    ~Impl() { shutdown(); }

    void shutdown() noexcept {
        stop.store(true, std::memory_order_release);
        if (worker.joinable()) {
            try { worker.join(); } catch (...) {}
        }
        read_queue.reset();
        for (auto& layer : layers) {
            if (!layer) { continue; }
            if (layer->kernel_event != nullptr) {
                (void)cudaEventDestroy(layer->kernel_event);
                layer->kernel_event = nullptr;
            }
            if (layer->fd >= 0) {
#if defined(__linux__)
                ::close(layer->fd);
#endif
                layer->fd = -1;
            }
        }
    }

    Layer& layer_at(std::uint32_t lane, std::uint32_t layer) {
        if (lane >= config.lanes || layer < 1 || layer >= config.layers) {
            throw std::out_of_range("QSA SSD layer is out of range");
        }
        return *layers[static_cast<std::size_t>(lane) * layers_per_lane + (layer - 1)];
    }

    RequestSlot* slot_at(int index) {
        return reinterpret_cast<RequestSlot*>(
            static_cast<unsigned char*>(request_buffer->data()) +
            static_cast<std::size_t>(index) * request_slot_bytes);
    }

    // Main thread only: wait until the layer's append kernel has retired and clear the busy flag.
    void wait_kernel(Layer& L) {
        if (!L.kernel_busy.load(std::memory_order_acquire)) { return; }
        CUDA_CHECK(cudaEventSynchronize(L.kernel_event));
        L.kernel_busy.store(false, std::memory_order_release);
    }

    bool flush_slot(Layer& L, int slot, int block, std::uint32_t gen) {
        const std::uint64_t offset =
            static_cast<std::uint64_t>(block) * L.layout.record_bytes;
        const void* source = L.hot_base + static_cast<std::uint64_t>(slot) * L.layout.record_bytes;
        if (!pwrite_all(L.fd, source, L.layout.record_bytes, offset)) {
            store_release(&L.map.control[kQsaSsdError], 3);
            return false;
        }
        {
            std::lock_guard<std::mutex> lock(stats_mutex);
            ++stats.flushed_blocks;
        }
        if (L.map.slot_block[slot] == block && L.map.slot_gen[slot] == gen) {
            store_release_u(&L.map.slot_dirty[slot], 0);
            L.map.slot_complete[slot] = 1;
            if (static_cast<std::uint64_t>(block) + 1 > L.flushed_blocks) {
                L.flushed_blocks = static_cast<std::uint64_t>(block) + 1;
            }
        }
        return true;
    }

    // Frees one clean (or flushable) slot and returns it, or -1. Called under L.mutex with no
    // append kernel running for this layer.
    int evict_one(Layer& L, std::uint32_t round) {
        auto& m = L.map;
        const int frontier = load_acquire(&m.control[kQsaSsdFrontierBlock]);
        int hand           = load_acquire(&m.control[kQsaSsdHand]);
        for (int tries = 0; tries < m.slots * 2; ++tries) {
            hand = (hand + 1) % m.slots;
            const int slot = hand;
            if (m.slot_block[slot] < 0) { continue; }
            if (load_acquire_u(&m.slot_ref[slot]) == round) { continue; }
            if (load_acquire_u(&m.slot_busy[slot]) != 0) { continue; }
            const int b = m.slot_block[slot];
            // Never evict the frontier or the recent window: a rejected draft rewrites positions
            // in the last few blocks, and re-appending a mid-record token needs the block's
            // earlier tokens still in the record.
            if (frontier >= 0 && b + kEvictGuardBlocks > frontier) { continue; }
            if (m.slot_high[slot] != 3) { continue; }
            if (load_acquire_u(&m.slot_dirty[slot]) != 0) {
                (void)flush_slot(L, slot, b, m.slot_gen[slot]);
                if (load_acquire_u(&m.slot_dirty[slot]) != 0) { continue; }
            }
            store_release(&m.table[b], -1);
            m.slot_block[slot]    = -1;
            m.slot_complete[slot] = 0;
            m.slot_high[slot]     = 0;
            m.slot_dirty[slot]    = 0;
            m.slot_busy[slot]     = 0;
            store_release(&m.control[kQsaSsdHand], hand);
            {
                std::lock_guard<std::mutex> lock(stats_mutex);
                ++stats.evictions;
            }
            return slot;
        }
        return -1;
    }

    int acquire_slot(Layer& L, std::uint32_t round) {
        auto& m = L.map;
        const int fc = load_acquire(&m.control[kQsaSsdFreeCount]);
        if (fc > 0) {
            const int slot = m.free_slots[fc - 1];
            store_release(&m.control[kQsaSsdFreeCount], fc - 1);
            return slot;
        }
        return evict_one(L, round);
    }

    // Called by the worker with L.mutex held and the layer's append kernel not running.
    void drain_flush(Layer& L) {
        auto& m = L.map;
        int head = load_acquire(&m.control[kQsaSsdFlushHead]);
        const int tail = load_acquire(&m.control[kQsaSsdFlushTail]);
        int processed = 0;
        while (head != tail && processed < 16) {
            const int at = head % m.flush_capacity;
            const std::uint32_t b   = m.flush_entries[at * 3 + 0];
            const std::uint32_t s   = m.flush_entries[at * 3 + 1];
            const std::uint32_t gen = m.flush_entries[at * 3 + 2];
            ++head;
            store_release(&m.control[kQsaSsdFlushHead], head);
            ++processed;
            if (b >= static_cast<std::uint32_t>(m.blocks) ||
                s >= static_cast<std::uint32_t>(m.slots)) {
                continue;
            }
            const int slot = static_cast<int>(s);
            if (m.table[b] == static_cast<std::int32_t>(s) &&
                m.slot_block[slot] == static_cast<int>(b) && m.slot_gen[slot] == gen &&
                load_acquire_u(&m.slot_busy[slot]) == 0 &&
                load_acquire_u(&m.slot_dirty[slot]) != 0) {
                (void)flush_slot(L, slot, static_cast<int>(b), gen);
            }
        }
    }

    bool read_missing(Layer& L, const std::vector<int>& blocks,
                      const std::vector<int>& slots_of, std::uint64_t record_bytes) {
        if (blocks.empty()) { return true; }
        if (read_queue) {
            std::vector<QueuedFileRead> reads;
            reads.reserve(blocks.size());
            for (std::size_t i = 0; i < blocks.size(); ++i) {
                const std::uint64_t offset =
                    static_cast<std::uint64_t>(blocks[i]) * record_bytes;
                auto* destination = reinterpret_cast<std::uint8_t*>(
                    L.hot_base + static_cast<std::uint64_t>(slots_of[i]) * record_bytes);
                reads.push_back(QueuedFileRead{
                    static_cast<std::size_t>(L.file_index), offset,
                    std::span<std::uint8_t>(destination, static_cast<std::size_t>(record_bytes))});
            }
            try {
                read_queue->read(reads);
                return true;
            } catch (const std::exception&) {
                return false;
            }
        }
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            const std::uint64_t offset =
                static_cast<std::uint64_t>(blocks[i]) * record_bytes;
            void* destination =
                L.hot_base + static_cast<std::uint64_t>(slots_of[i]) * record_bytes;
            if (!pread_all(L.fd, destination, record_bytes, offset)) { return false; }
        }
        return true;
    }

    // Returns false when the layer's append kernel is still in flight: the request slot stays
    // published (state 2) and the worker retries after the main thread clears the busy flag.
    bool process_request(RequestSlot* slot) {
        const std::uint32_t lane   = slot->lane;
        const std::uint32_t layer  = slot->layer;
        const int tokens           = static_cast<int>(slot->tokens);
        const int first            = slot->first;
        const std::uint32_t count  = slot->count;
        int error = 0;
        const auto started = std::chrono::steady_clock::now();
        try {
            Layer& L = layer_at(lane, layer);
            std::lock_guard<std::mutex> lock(L.mutex);
            if (L.kernel_busy.load(std::memory_order_acquire)) { return false; }
            auto& m = L.map;
            if (load_acquire(&m.control[kQsaSsdError]) != 0) {
                error = 2;
            } else {
                const int frontier = load_acquire(&m.control[kQsaSsdFrontierBlock]);
                const int low  = first >> 2;
                const int high = (first + tokens - 1) >> 2;
                const std::uint32_t round =
                    static_cast<std::uint32_t>(++m.control[kQsaSsdRound]);
                std::vector<int> missing;
                std::vector<int> slots_of;
                std::uint64_t hits = 0;
                missing.reserve(count);
                for (std::uint32_t i = 0; i < count && error == 0; ++i) {
                    const int b = slot->ids[i];
                    if (b < 0 || b >= m.blocks) { continue; }
                    if (b >= low && b <= high) { continue; }
                    int value = load_acquire(&m.table[b]);
                    if (value >= 0) {
                        store_release_u(&m.slot_ref[value], round);
                        ++hits;
                        continue;
                    }
                    if (value == -2) { continue; }
                    if (b >= frontier) {
                        error = 4; // block neither resident nor appended yet
                        break;
                    }
                    if (!__atomic_compare_exchange_n(&m.table[b], &value, -2, false,
                                                     __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                        if (value >= 0) { store_release_u(&m.slot_ref[value], round); ++hits; }
                        continue;
                    }
                    const int hot_slot = acquire_slot(L, round);
                    if (hot_slot < 0) {
                        store_release(&m.table[b], -1);
                        error = 5; // no evictable slot
                        break;
                    }
                    m.slot_block[hot_slot]    = b;
                    m.slot_dirty[hot_slot]    = 0;
                    m.slot_complete[hot_slot] = 0;
                    m.slot_high[hot_slot]     = 0;
                    m.slot_busy[hot_slot]     = 1;
                    ++m.slot_gen[hot_slot];
                    store_release_u(&m.slot_ref[hot_slot], round);
                    missing.push_back(b);
                    slots_of.push_back(hot_slot);
                }
                bool ok = error == 0;
                if (ok) {
                    ok = read_missing(L, missing, slots_of, L.layout.record_bytes);
                    if (!ok) { error = 6; }
                }
                if (ok) {
                    for (std::size_t i = 0; i < missing.size(); ++i) {
                        const int b = missing[i];
                        const int hot_slot = slots_of[i];
                        m.slot_block[hot_slot]    = b;
                        m.slot_dirty[hot_slot]    = 0;
                        m.slot_complete[hot_slot] = 1;
                        m.slot_high[hot_slot]     = 3;
                        m.slot_busy[hot_slot]     = 0;
                        store_release(&m.table[b], hot_slot);
                    }
                } else {
                    for (std::size_t i = 0; i < missing.size(); ++i) {
                        const int b = missing[i];
                        if (load_acquire(&m.table[b]) == -2) { store_release(&m.table[b], -1); }
                        const int hot_slot = slots_of[i];
                        m.slot_block[hot_slot]    = -1;
                        m.slot_dirty[hot_slot]    = 0;
                        m.slot_complete[hot_slot] = 0;
                        m.slot_high[hot_slot]     = 0;
                        m.slot_busy[hot_slot]     = 0;
                        push_free_locked(L, hot_slot);
                    }
                    store_release(&m.control[kQsaSsdError], error);
                }
                const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now() - started)
                                         .count();
                {
                    std::lock_guard<std::mutex> lock_stats(stats_mutex);
                    ++stats.prefetch_requests;
                    stats.prefetch_blocks += missing.size();
                    stats.prefetch_hits += hits;
                    stats.prefetch_ns += static_cast<std::uint64_t>(elapsed);
                }
            }
        } catch (const std::exception&) {
            error = 7;
        }
        slot->error = error;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        __atomic_store_n(&slot->state, 3u, __ATOMIC_RELEASE);
        return true;
    }

    void worker_main() {
        while (!stop.load(std::memory_order_acquire)) {
            bool busy = false;
            for (int i = 0; i < kRequestSlots; ++i) {
                RequestSlot* slot = slot_at(i);
                if (__atomic_load_n(&slot->state, __ATOMIC_ACQUIRE) == 2u) {
                    if (process_request(slot)) { busy = true; }
                }
            }
            for (auto& ptr : layers) {
                Layer& L = *ptr;
                if (L.kernel_busy.load(std::memory_order_acquire)) { continue; }
                if (load_acquire(&L.map.control[kQsaSsdFlushTail]) !=
                    load_acquire(&L.map.control[kQsaSsdFlushHead])) {
                    try {
                        std::lock_guard<std::mutex> lock(L.mutex);
                        if (L.kernel_busy.load(std::memory_order_acquire)) { continue; }
                        drain_flush(L);
                    } catch (const std::exception&) {}
                    busy = true;
                }
            }
            if (!busy) { std::this_thread::sleep_for(std::chrono::microseconds(50)); }
        }
    }

    // Called under L.mutex with the layer's append kernel not running.
    void ensure_free(Layer& L, int needed) {
        auto& m = L.map;
        while (load_acquire(&m.control[kQsaSsdFreeCount]) < needed) {
            const std::uint32_t current =
                static_cast<std::uint32_t>(load_acquire(&m.control[kQsaSsdRound]));
            const std::uint32_t round = current == 0 ? kNoRefRound : current;
            const int slot = evict_one(L, round);
            if (slot < 0) {
                throw std::runtime_error(
                    "QSA SSD hot pool has no evictable slot (all dirty or referenced)");
            }
            push_free_locked(L, slot);
        }
    }
};

std::uint64_t QsaSsdTier::pinned_bytes(const Config& config, std::uint64_t* staging_bytes) {
    if (config.layers < 2 || config.lanes == 0 || config.host_resident_positions == 0 ||
        config.capacity == 0 || config.pages == 0 || config.heads == 0) {
        throw std::invalid_argument("QSA SSD tier geometry is incomplete");
    }
    if (config.host_resident_positions < kMinHostPositions) {
        throw std::invalid_argument("--hostKV-resident must be at least " +
                                    std::to_string(kMinHostPositions) + " positions");
    }
    const QsaSsdRecordLayout layout = qsa_ssd_record_layout(config.pool_template);
    const std::uint64_t slots =
        (static_cast<std::uint64_t>(config.host_resident_positions) + kQsaSsdBlockTokens - 1) /
        kQsaSsdBlockTokens;
    const std::uint64_t blocks =
        static_cast<std::uint64_t>(config.pages) * (kPagedKVPageSize / kQsaSsdBlockTokens);
    const std::uint64_t regions =
        static_cast<std::uint64_t>(config.lanes) * (config.layers - 1);
    const std::uint64_t hot_bytes = regions * slots * layout.record_bytes;
    const std::uint64_t map_bytes =
        regions * qsa_ssd_hot_map_bytes(static_cast<std::int32_t>(blocks),
                                        static_cast<std::int32_t>(slots), kFlushCapacity);
    const std::uint64_t staging_layer_bytes =
        static_cast<std::uint64_t>(256) * kPagedKVPageSize * config.heads * config.pages *
        dtype_size(DType::BF16) * 2;
    const std::uint64_t staging = static_cast<std::uint64_t>(config.lanes) * staging_layer_bytes;
    const std::uint64_t ids_capacity =
        static_cast<std::uint64_t>(config.block_budget) * config.max_tokens + config.max_tokens;
    if (ids_capacity == 0 || ids_capacity > (1ULL << 16)) {
        throw std::invalid_argument(
            "QSA SSD prefetch selection is too wide for --qsa-top-blocks; lower it or run "
            "without --hostKV-resident");
    }
    const std::uint64_t request_bytes =
        static_cast<std::uint64_t>(kRequestSlots) *
        (kRequestHeaderBytes + ids_capacity * sizeof(std::int32_t));
    if (staging_bytes != nullptr) { *staging_bytes = staging; }
    return hot_bytes + map_bytes + staging + request_bytes + (1ULL << 20);
}

QsaSsdTier::QsaSsdTier(const Config& config, std::vector<LayerInit> init_layers)
    : impl_(std::make_unique<Impl>()) {
    Impl& im = *impl_;
    im.config = config;
    if (config.layers < 2 || config.lanes == 0 || config.host_resident_positions == 0 ||
        config.capacity == 0 || config.pages == 0 || config.heads == 0 || config.directory.empty()) {
        throw std::invalid_argument("QSA SSD tier configuration is incomplete");
    }
    if (config.host_resident_positions < kMinHostPositions) {
        throw std::invalid_argument("--hostKV-resident must be at least " +
                                    std::to_string(kMinHostPositions) + " positions");
    }
    if (config.identity.dtype != DType::I32 || config.identity.data == nullptr ||
        config.identity.ne[0] != static_cast<std::int32_t>(config.pages)) {
        throw std::invalid_argument("QSA SSD tier needs the shared identity block table");
    }
    im.layout           = qsa_ssd_record_layout(config.pool_template);
    im.layers_per_lane  = config.layers - 1;
    im.slots            = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(config.host_resident_positions) + kQsaSsdBlockTokens - 1) /
        kQsaSsdBlockTokens);
    im.blocks = static_cast<std::uint32_t>(
        static_cast<std::uint64_t>(config.pages) * (kPagedKVPageSize / kQsaSsdBlockTokens));
    im.ids_capacity = config.block_budget * config.max_tokens + config.max_tokens;
    if (im.ids_capacity == 0 || im.ids_capacity > (1U << 16)) {
        throw std::invalid_argument("QSA SSD tier request capacity is out of range");
    }
    im.request_slot_bytes = kRequestHeaderBytes + static_cast<std::size_t>(im.ids_capacity) * 4;
    if (init_layers.size() != static_cast<std::size_t>(config.lanes) * im.layers_per_lane) {
        throw std::invalid_argument("QSA SSD tier layer list does not match lanes x layers");
    }

    // The directory must be on a real disk filesystem, and the worst-case files must fit with
    // headroom: this is the guard against filling (and thrashing) the system disk.
    std::filesystem::create_directories(config.directory);
#if defined(__linux__)
    struct statfs fs {};
    if (::statfs(config.directory.c_str(), &fs) != 0) {
        throw std::runtime_error("QSA SSD tier cannot stat " + config.directory + ": " +
                                 std::strerror(errno));
    }
    if (fs.f_type == 0x01021994 /* TMPFS_MAGIC */ || fs.f_type == 0x858458f6 /* RAMFS_MAGIC */) {
        throw std::invalid_argument(
            "QSA SSD tier directory " + config.directory +
            " is on tmpfs/ramfs; put it on the system ext4 disk (e.g. /var/tmp/ninfer-kv-ssd)");
    }
    const std::uint64_t available =
        static_cast<std::uint64_t>(fs.f_bavail) * static_cast<std::uint64_t>(fs.f_frsize);
    const std::uint64_t worst =
        static_cast<std::uint64_t>(config.lanes) * im.layers_per_lane * im.blocks *
        im.layout.record_bytes;
    constexpr std::uint64_t kHeadroom = 1ULL << 30;
    if (worst + kHeadroom > available) {
        throw std::invalid_argument(
            "QSA SSD tier needs up to " + std::to_string(worst >> 20) + " MiB on " +
            config.directory + " but only " + std::to_string(available >> 20) +
            " MiB is free; lower --max-context, --max-concurrency or --hostKV-resident, or pick "
            "a larger disk");
    }
#else
    throw std::runtime_error("QSA SSD tier needs Linux O_DIRECT");
#endif

    im.scratch.resize(im.layout.record_bytes);
    im.paths.reserve(static_cast<std::size_t>(config.lanes) * im.layers_per_lane);
    im.layers.reserve(static_cast<std::size_t>(config.lanes) * im.layers_per_lane);
    for (std::uint32_t lane = 0; lane < config.lanes; ++lane) {
        for (std::uint32_t layer = 1; layer < config.layers; ++layer) {
            auto L = std::make_unique<Layer>();
            L->lane  = lane;
            L->layer = layer;
            L->layout = im.layout;
            bool found = false;
            for (const LayerInit& init : init_layers) {
                if (init.lane == lane && init.layer == layer) {
                    L->pool = init.pool;
                    found   = true;
                    break;
                }
            }
            if (!found) { throw std::invalid_argument("QSA SSD tier is missing a layer's pool view"); }
            const std::uint64_t hot_bytes =
                static_cast<std::uint64_t>(im.slots) * im.layout.record_bytes;
            im.buffers.push_back(std::make_unique<PinnedHostBuffer>(hot_bytes));
            L->hot_buf  = im.buffers.back().get();
            L->hot_base = static_cast<unsigned char*>(L->hot_buf->data());
            const std::size_t map_bytes = qsa_ssd_hot_map_bytes(
                static_cast<std::int32_t>(im.blocks), static_cast<std::int32_t>(im.slots),
                kFlushCapacity);
            im.buffers.push_back(std::make_unique<PinnedHostBuffer>(map_bytes));
            std::memset(im.buffers.back()->data(), 0, map_bytes);
            L->map = qsa_ssd_hot_map(im.buffers.back()->data(),
                                     static_cast<std::int32_t>(im.blocks),
                                     static_cast<std::int32_t>(im.slots), kFlushCapacity);
            init_hot_map(*L);
            im.buffers.push_back(
                std::make_unique<PinnedHostBuffer>(kReservedSlots * sizeof(std::int32_t)));
            L->reserve_buf = im.buffers.back().get();
            L->reserved = static_cast<std::int32_t*>(L->reserve_buf->data());
            std::memset(L->reserved, 0, kReservedSlots * sizeof(std::int32_t));
            CUDA_CHECK(cudaEventCreateWithFlags(&L->kernel_event, cudaEventDisableTiming));
            L->file_index = static_cast<int>(im.paths.size());
            L->path = (std::filesystem::path(config.directory) /
                       ("lane" + std::to_string(lane) + "_layer" + std::to_string(layer) + ".kv"))
                          .string();
            im.paths.push_back(L->path);
            im.layers.push_back(std::move(L));
        }
    }

    // Create/truncate the files, then open the shared read queue over them.
    for (auto& ptr : im.layers) {
        Layer& L = *ptr;
#if defined(__linux__)
        int fd = ::open(L.path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_DIRECT, 0644);
        if (fd < 0 && errno == EINVAL) {
            im.direct_io = false;
            fd = ::open(L.path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        }
        if (fd < 0) {
            throw std::runtime_error("QSA SSD tier cannot open " + L.path + ": " +
                                     std::strerror(errno));
        }
        if (::ftruncate(fd, 0) != 0) {
            ::close(fd);
            throw std::runtime_error("QSA SSD tier cannot truncate " + L.path + ": " +
                                     std::strerror(errno));
        }
        L.fd = fd;
#endif
    }
    try {
        im.read_queue = FileReadQueue::open(im.paths, im.direct_io, kFileReadDepth);
    } catch (const std::exception&) {
        im.read_queue.reset(); // fall back to positioned pread on the layer's own fd
    }

    // Per-lane pinned prefill staging (one full layer history, 64-token pages, identity table).
    const std::uint64_t staging_layer_bytes =
        static_cast<std::uint64_t>(256) * kPagedKVPageSize * config.heads * config.pages *
        dtype_size(DType::BF16) * 2;
    for (std::uint32_t lane = 0; lane < config.lanes; ++lane) {
        im.buffers.push_back(std::make_unique<PinnedHostBuffer>(staging_layer_bytes));
        PagedKVLayerView view{};
        unsigned char* base = static_cast<unsigned char*>(im.buffers.back()->data());
        std::uint64_t cursor = 0;
        const std::uint64_t plane_bytes =
            static_cast<std::uint64_t>(256) * kPagedKVPageSize * config.heads * config.pages *
            dtype_size(DType::BF16);
        view.k_pages = Tensor(base + cursor, DType::BF16,
                              {256, kPagedKVPageSize, static_cast<std::int32_t>(config.heads),
                               static_cast<std::int32_t>(config.pages)});
        cursor += plane_bytes;
        view.v_pages = Tensor(base + cursor, DType::BF16,
                              {256, kPagedKVPageSize, static_cast<std::int32_t>(config.heads),
                               static_cast<std::int32_t>(config.pages)});
        view.block_table  = config.identity;
        view.head_dim     = 256;
        view.num_kv_heads = static_cast<std::int32_t>(config.heads);
        view.storage      = config.pool_template.storage;
        im.staging_views.push_back(view);
    }

    const std::size_t request_bytes =
        static_cast<std::size_t>(kRequestSlots) * im.request_slot_bytes;
    im.request_buffer = std::make_unique<PinnedHostBuffer>(request_bytes);
    std::memset(im.request_buffer->data(), 0, request_bytes);

    im.worker = std::thread([&im] { im.worker_main(); });
}

QsaSsdTier::~QsaSsdTier() = default;

const PagedKVLayerView& QsaSsdTier::staging_view(std::uint32_t lane) const {
    if (lane >= impl_->config.lanes) { throw std::out_of_range("QSA SSD staging lane"); }
    return impl_->staging_views[lane];
}

void QsaSsdTier::load_history(std::uint32_t lane, std::uint32_t layer,
                              std::uint32_t first_position) {
    Impl& im = *impl_;
    Layer& L = im.layer_at(lane, layer);
    const PagedKVLayerView& staging = im.staging_views[lane];
    const std::uint64_t record_bytes = L.layout.record_bytes;
    const std::uint32_t heads = L.layout.heads;
    const std::uint32_t used_blocks =
        (first_position + kQsaSsdBlockTokens - 1) / kQsaSsdBlockTokens;
    std::lock_guard<std::mutex> lock(L.mutex);
    im.wait_kernel(L);
    const int frontier = load_acquire(&L.map.control[kQsaSsdFrontierBlock]);
    int hits = 0, reads = 0;
    for (std::uint32_t b = 0; b < used_blocks && b < im.blocks; ++b) {
        const unsigned char* source = nullptr;
        const int slot = L.map.table[b];
        if (slot >= 0) { ++hits; } else { ++reads; }
        if (slot >= 0) {
            source = L.hot_base + static_cast<std::uint64_t>(slot) * record_bytes;
        } else {
            if (static_cast<int>(b) >= frontier) {
                throw std::runtime_error("QSA SSD prefill history block " + std::to_string(b) +
                                         " is neither in the hot pool nor written to its file");
            }
            if (!pread_all(L.fd, im.scratch.data(), record_bytes,
                           static_cast<std::uint64_t>(b) * record_bytes)) {
                throw std::runtime_error("QSA SSD prefill history read failed at block " +
                                         std::to_string(b));
            }
            source = im.scratch.data();
        }
        const std::uint32_t page   = b / (kPagedKVPageSize / kQsaSsdBlockTokens);
        const std::uint32_t within = (b % (kPagedKVPageSize / kQsaSsdBlockTokens)) *
                                     kQsaSsdBlockTokens;
        const Tensor* planes[4] = {&staging.k_pages, &staging.v_pages,
                                   &staging.k_scale_pages, &staging.v_scale_pages};
        for (std::uint32_t a = 0; a < L.layout.plane_count; ++a) {
            if (planes[a]->data == nullptr) { continue; }
            const std::uint32_t row_bytes = L.layout.row_bytes[a];
            auto* dst_plane = static_cast<unsigned char*>(planes[a]->data);
            for (std::uint32_t h = 0; h < heads; ++h) {
                const std::size_t src_off =
                    L.layout.plane_offset[a] + static_cast<std::size_t>(h) * 4 * row_bytes;
                const std::size_t dst_off =
                    (static_cast<std::size_t>(page) * heads + h) * kPagedKVPageSize * row_bytes +
                    static_cast<std::size_t>(within) * row_bytes;
                std::memcpy(dst_plane + dst_off, source + src_off, 4 * row_bytes);
            }
        }
    }
    if (ssd_debug()) { std::fprintf(stderr, "[ssd] load_history lane %u layer %u first %u used %u frontier %d hits %d reads %d\n", lane, layer, first_position, used_blocks, frontier, hits, reads); }
}

void QsaSsdTier::wait_prefetch(std::uint32_t lane, std::uint32_t layer) {
    Impl& im = *impl_;
    Layer& L = im.layer_at(lane, layer);
    const int index = L.pending_slot;
    if (index < 0) { return; }
    RequestSlot* slot = im.slot_at(index);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    for (;;) {
        if (__atomic_load_n(&slot->state, __ATOMIC_ACQUIRE) == 3u) { break; }
        if (std::chrono::steady_clock::now() > deadline) {
            throw std::runtime_error("QSA SSD prefetch timed out (lane " + std::to_string(lane) +
                                     ", layer " + std::to_string(layer) + ")");
        }
        std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    const int error = slot->error;
    __atomic_store_n(&slot->state, 0u, __ATOMIC_RELEASE);
    L.pending_slot = -1;
    if (error != 0) {
        const char* what = "unknown";
        switch (error) {
            case 1: what = "prefetch request overflowed the mailbox"; break;
            case 2: what = "flush ring overflowed"; break;
            case 3: what = "SSD write failed"; break;
            case 4: what = "selected block is not in the hot pool and not yet appended"; break;
            case 5: what = "hot pool has no evictable slot (raise --hostKV-resident; a verify call "
                           "needs room for every column's selection)"; break;
            case 6: what = "SSD read failed"; break;
            case 7: what = "worker raised an exception"; break;
        }
        throw std::runtime_error(std::string("QSA SSD prefetch failed (code ") +
                                 std::to_string(error) + ": " + what + ") (lane " +
                                 std::to_string(lane) + ", layer " + std::to_string(layer) + ")");
    }
    const int hot_error = load_acquire(&L.map.control[kQsaSsdError]);
    if (hot_error != 0) {
        const char* what = "unknown";
        switch (hot_error) {
            case 1: what = "append ran out of reserved hot slots"; break;
            case 2: what = "flush ring overflowed"; break;
            case 3: what = "SSD write failed"; break;
            case 4: what = "append wrote a mid-record token whose block was not resident"; break;
        }
        throw std::runtime_error(std::string("QSA SSD hot pool error (code ") +
                                 std::to_string(hot_error) + ": " + what + ") (lane " +
                                 std::to_string(lane) + ", layer " + std::to_string(layer) + ")");
    }
}

void QsaSsdTier::request_prefetch(std::uint32_t lane, std::uint32_t layer, const Tensor& selected,
                                  const Tensor& counts, const void* first_device_word,
                                  std::int32_t tokens, cudaStream_t stream) {
    Impl& im = *impl_;
    Layer& L = im.layer_at(lane, layer);
    if (L.pending_slot >= 0) {
        throw std::logic_error("QSA SSD prefetch is already pending for this layer");
    }
    if (selected.dtype != DType::I32 || counts.dtype != DType::I32 || selected.data == nullptr ||
        counts.data == nullptr || selected.ne[1] != tokens || counts.ne[0] != tokens ||
        tokens <= 0 || tokens > 16 || first_device_word == nullptr) {
        throw std::invalid_argument("QSA SSD prefetch request has invalid tensors");
    }
    const std::int32_t stride = selected.ne[0];
    if (stride <= 0 ||
        static_cast<std::int64_t>(stride) * tokens + tokens > im.ids_capacity) {
        throw std::invalid_argument("QSA SSD prefetch selection exceeds the request mailbox");
    }
    // The worker may touch the layer's map as soon as the collect kernel publishes the request;
    // make sure the previous append kernel for this layer has retired first.
    im.wait_kernel(L);
    int index = -1;
    for (int i = 0; i < kRequestSlots; ++i) {
        RequestSlot* slot = im.slot_at(i);
        if (__atomic_load_n(&slot->state, __ATOMIC_ACQUIRE) == 0u) {
            index = i;
            break;
        }
    }
    if (index < 0) { throw std::runtime_error("QSA SSD request mailbox is full"); }
    RequestSlot* slot = im.slot_at(index);
    slot->lane   = lane;
    slot->layer  = layer;
    slot->tokens = static_cast<std::uint32_t>(tokens);
    slot->stride = static_cast<std::uint32_t>(stride);
    slot->count  = 0;
    slot->first  = 0;
    slot->error  = 0;
    __atomic_store_n(&slot->state, 1u, __ATOMIC_RELEASE);
    L.pending_slot = index;
    try {
        qsa_ssd_detail::launch_collect(selected.data, counts.data, first_device_word, tokens,
                                       stride, slot, im.ids_capacity, stream);
    } catch (...) {
        L.pending_slot = -1;
        __atomic_store_n(&slot->state, 0u, __ATOMIC_RELEASE);
        throw;
    }
}

void QsaSsdTier::append(const Tensor& k, const Tensor& v, const Tensor& positions,
                        std::uint32_t lane, std::uint32_t layer, cudaStream_t stream) {
    Impl& im = *impl_;
    Layer& L = im.layer_at(lane, layer);
    const int tokens = k.ne[2];
    if (k.dtype != DType::BF16 || v.dtype != DType::BF16 || !k.is_contiguous() ||
        !v.is_contiguous() || positions.dtype != DType::I32 || !positions.is_contiguous() ||
        k.ne[0] != 256 || v.ne[0] != 256 || k.ne[1] != static_cast<std::int32_t>(im.layout.heads) ||
        v.ne[1] != k.ne[1] || k.ne[3] != 1 || v.ne[3] != 1 || k.ne[2] != tokens ||
        v.ne[2] != tokens || positions.ne[0] != tokens || tokens <= 0) {
        throw std::invalid_argument("QSA SSD append expects BF16 [256,heads,W] and I32 [W]");
    }
    for (int offset = 0; offset < tokens; offset += kAppendBatchTokens) {
        const int batch = std::min(tokens - offset, kAppendBatchTokens);
        const int needed = (batch + 3) / 4 + 1;
        if (needed > kReservedSlots) {
            throw std::logic_error("QSA SSD append batch needs too many reserved slots");
        }
        const Tensor kb = k.slice(2, offset, batch);
        const Tensor vb = v.slice(2, offset, batch);
        const Tensor pb = positions.slice(0, offset, batch);
        {
            std::lock_guard<std::mutex> lock(L.mutex);
            im.wait_kernel(L);
            im.ensure_free(L, needed);
            const int fc = L.map.control[kQsaSsdFreeCount] - needed;
            if (fc < 0) { throw std::logic_error("QSA SSD free stack underflow"); }
            for (int i = 0; i < needed; ++i) { L.reserved[i] = L.map.free_slots[fc + i]; }
            store_release(&L.map.control[kQsaSsdFreeCount], fc);
            L.kernel_busy.store(true, std::memory_order_release);
        }
        try {
            qsa_ssd_detail::launch_append_bf16(kb.data, vb.data, pb.data, batch, L.map, L.layout,
                                               L.hot_base, L.reserved, needed, stream);
            CUDA_CHECK(cudaEventRecord(L.kernel_event, stream));
        } catch (...) {
            std::lock_guard<std::mutex> lock(L.mutex);
            L.kernel_busy.store(false, std::memory_order_release);
            throw;
        }
        if (offset + batch < tokens) { im.wait_kernel(L); }
    }
}

void QsaSsdTier::seal_stream(std::uint32_t lane, std::uint32_t layer, cudaStream_t stream) {
    Impl& im = *impl_;
    Layer& L = im.layer_at(lane, layer);
    if (!L.kernel_busy.load(std::memory_order_acquire)) { return; }
    CUDA_CHECK(cudaEventRecord(L.kernel_event, stream));
}

KvStreamHotSource QsaSsdTier::hot_source(std::uint32_t lane, std::uint32_t layer) const {
    Impl& im = *impl_;
    Layer& L = im.layer_at(lane, layer);
    KvStreamHotSource source{};
    source.base         = L.hot_base;
    source.table        = L.map.table;
    source.record_bytes = L.layout.record_bytes;
    source.plane_count  = static_cast<std::int32_t>(L.layout.plane_count);
    source.slots        = L.map.slots;
    for (std::uint32_t a = 0; a < L.layout.plane_count && a < 4; ++a) {
        source.plane_offset[a] = L.layout.plane_offset[a];
        source.plane_bytes[a]  = static_cast<std::int32_t>(L.layout.plane_bytes[a]);
    }
    return source;
}

void QsaSsdTier::reset_layer(std::uint32_t lane, std::uint32_t layer) {
    Impl& im = *impl_;
    Layer& L = im.layer_at(lane, layer);
    wait_prefetch(lane, layer);
    std::lock_guard<std::mutex> lock(L.mutex);
    im.wait_kernel(L);
#if defined(__linux__)
    if (::ftruncate(L.fd, 0) != 0) {
        throw std::runtime_error("QSA SSD tier cannot truncate " + L.path + ": " +
                                 std::strerror(errno));
    }
#endif
    init_hot_map(L);
    L.flushed_blocks = 0;
}

void QsaSsdTier::reset_lane(std::uint32_t lane) {
    Impl& im = *impl_;
    if (lane >= im.config.lanes) { return; }
    for (std::uint32_t layer = 1; layer < im.config.layers; ++layer) {
        reset_layer(lane, layer);
    }
}

void QsaSsdTier::check_errors() {
    Impl& im = *impl_;
    for (auto& ptr : im.layers) {
        Layer& L = *ptr;
        const int error = load_acquire(&L.map.control[kQsaSsdError]);
        if (error != 0) {
            throw std::runtime_error("QSA SSD tier error code " + std::to_string(error) +
                                     " at lane " + std::to_string(L.lane) + ", layer " +
                                     std::to_string(L.layer));
        }
    }
}

QsaSsdTier::Stats QsaSsdTier::stats() const {
    const Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(const_cast<Impl&>(im).stats_mutex);
    return im.stats;
}

} // namespace ninfer::ops
