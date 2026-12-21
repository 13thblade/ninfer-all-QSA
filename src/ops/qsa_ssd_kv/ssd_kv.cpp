// The QSA SSD tier's host side: pinned hot pools, CLOCK residency maps, reader workers that
// turn prefetch requests into batched O_DIRECT reads, a dedicated writer that drains the flush
// rings with coalesced writes, and the batched prefill history loader.
#include "ninfer/ops/qsa_ssd_kv.h"

#include "core/device_launch.h"
#include "core/file_read_queue.h"
#include "core/pinned_memory.h"
#include "ops/qsa_ssd_kv/ssd_kv_internal.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#if defined(__linux__)
#    include <cerrno>
#    include <fcntl.h>
#    include <linux/io_uring.h>
#    include <sys/mman.h>
#    include <sys/stat.h>
#    include <sys/statfs.h>
#    include <sys/syscall.h>
#    include <sys/uio.h>
#    include <sys/vfs.h>
#    include <unistd.h>
#else
#    include <fcntl.h>
#    include <sys/stat.h>
#endif

namespace ninfer::ops {
namespace {

using qsa_ssd_detail::kAppendBatchTokens;
using qsa_ssd_detail::kRequestHeaderBytes;
using qsa_ssd_detail::kRequestSlots;
using qsa_ssd_detail::RequestSlot;

constexpr std::int32_t kFlushCapacity       = 32768;
constexpr std::size_t kAlign                = 256;
constexpr std::size_t kFileReadDepth        = 512;
constexpr std::size_t kPrefillMaxRunBytes   = 1u << 20;  // coalesced history read cap
constexpr std::size_t kPrefillBufferBytes   = 64u << 20; // pageable aligned read buffer
constexpr std::size_t kPrefillMaxReads      = 128;
constexpr std::size_t kWriteBufferBytes     = 32u << 20; // coalesced flush write buffer
constexpr std::size_t kWriteRingDepth       = 64;
constexpr std::size_t kIoAlignment          = 4096;
constexpr std::uint32_t kSlotClaimed        = 4u; // request mailbox state claimed by a reader
constexpr int kReservedSlots = qsa_ssd_detail::kAppendBatchTokens / 4 + 1;
constexpr int kEvictGuardBlocks             = 8;  // last blocks (speculative drafts) stay resident
constexpr std::uint32_t kMinHostPositions   = 128;
constexpr std::uint32_t kNoRefRound         = 0xFFFFFFFFu;
constexpr std::uint64_t kCancelCompletion   = std::uint64_t{1} << 63;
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

struct AlignedBuffer {
    unsigned char* data  = nullptr;
    std::size_t bytes    = 0;
    AlignedBuffer()      = default;
    explicit AlignedBuffer(std::size_t size) { allocate(size); }
    ~AlignedBuffer() { release(); }
    AlignedBuffer(const AlignedBuffer&)            = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    void allocate(std::size_t size) {
        release();
        data = static_cast<unsigned char*>(
            ::operator new(size, std::align_val_t{kIoAlignment}));
        bytes = size;
    }
    void release() {
        if (data != nullptr) {
            ::operator delete(data, std::align_val_t{kIoAlignment});
            data  = nullptr;
            bytes = 0;
        }
    }
};

#if defined(__linux__)
struct WriteOp {
    int fd               = -1;
    std::uint64_t offset = 0;
    const unsigned char* src = nullptr;
    std::size_t bytes    = 0;
};

// A small io_uring writer over the layers' O_DIRECT fds. write_all() keeps up to `depth`
// aligned writes in flight and returns only after every submitted operation completed, so the
// caller may reuse the source buffers immediately.
class WriteRing {
public:
    explicit WriteRing(std::size_t depth) : depth_(depth) {
        io_uring_params params{};
        const int ring = static_cast<int>(
            ::syscall(__NR_io_uring_setup, static_cast<unsigned>(depth), &params));
        if (ring < 0) { return; }
        ring_ = ring;
        sq_bytes_ = params.sq_off.array + params.sq_entries * sizeof(unsigned);
        cq_bytes_ = params.cq_off.cqes + params.cq_entries * sizeof(io_uring_cqe);
        const bool shared = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (shared) { sq_bytes_ = std::max(sq_bytes_, cq_bytes_); }
        const auto map = [&](std::size_t bytes, std::uint64_t offset) -> void* {
            void* memory = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, ring_,
                                  offset);
            return memory == MAP_FAILED ? nullptr : memory;
        };
        sq_map_ = map(sq_bytes_, IORING_OFF_SQ_RING);
        if (sq_map_ == nullptr) { return; }
        cq_map_ = shared ? sq_map_ : map(cq_bytes_, IORING_OFF_CQ_RING);
        if (cq_map_ == nullptr) { return; }
        entries_bytes_ = params.sq_entries * sizeof(io_uring_sqe);
        entries_map_ = map(entries_bytes_, IORING_OFF_SQES);
        if (entries_map_ == nullptr) { return; }
        const auto field = [](void* base, unsigned offset) {
            return reinterpret_cast<unsigned*>(static_cast<std::uint8_t*>(base) + offset);
        };
        sq_head_ = field(sq_map_, params.sq_off.head);
        sq_tail_ = field(sq_map_, params.sq_off.tail);
        sq_mask_ = field(sq_map_, params.sq_off.ring_mask);
        sq_array_ = field(sq_map_, params.sq_off.array);
        cq_head_ = field(cq_map_, params.cq_off.head);
        cq_tail_ = field(cq_map_, params.cq_off.tail);
        cq_mask_ = field(cq_map_, params.cq_off.ring_mask);
        entries_ = static_cast<io_uring_sqe*>(entries_map_);
        completions_ = reinterpret_cast<io_uring_cqe*>(
            static_cast<std::uint8_t*>(cq_map_) + params.cq_off.cqes);
        ready_ = true;
    }
    ~WriteRing() {
#if defined(__linux__)
        if (entries_map_ != nullptr) { ::munmap(entries_map_, entries_bytes_); }
        if (cq_map_ != nullptr && cq_map_ != sq_map_) { ::munmap(cq_map_, cq_bytes_); }
        if (sq_map_ != nullptr) { ::munmap(sq_map_, sq_bytes_); }
        if (ring_ >= 0) { ::close(ring_); }
#endif
    }
    WriteRing(const WriteRing&)            = delete;
    WriteRing& operator=(const WriteRing&) = delete;

    [[nodiscard]] bool ready() const noexcept { return ready_; }

    bool write_all(const std::vector<WriteOp>& ops) {
        if (ops.empty()) { return true; }
        if (!ready_) {
            for (const auto& op : ops) {
                if (!pwrite_all(op.fd, op.src, op.bytes, op.offset)) { return false; }
            }
            return true;
        }
        bool all_ok = true;
        for (std::size_t base = 0; base < ops.size(); base += depth_) {
            const std::size_t n = std::min(depth_, ops.size() - base);
            if (!write_batch(ops, base, n)) { all_ok = false; }
        }
        return all_ok;
    }

private:
    bool flush_sq() noexcept {
        for (;;) {
            const unsigned head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
            const unsigned tail = __atomic_load_n(sq_tail_, __ATOMIC_ACQUIRE);
            if (head == tail) { return true; }
            const long r = ::syscall(__NR_io_uring_enter, ring_, tail - head, 0, 0, nullptr, 0);
            if (r >= 0 || errno == EINTR) { continue; }
            return false;
        }
    }

    bool write_batch(const std::vector<WriteOp>& ops, std::size_t base, std::size_t n) {
        std::vector<std::size_t> have(n, 0);
        std::vector<std::uint8_t> finished(n, 0);
        std::size_t active = n;
        bool ok = true;
        bool cancel_issued = false;
        const auto enqueue = [&](std::size_t j) {
            const auto& op = ops[base + j];
            const unsigned tail = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);
            const unsigned entry = tail & *sq_mask_;
            io_uring_sqe& sqe = entries_[entry];
            sqe = {};
            sqe.opcode = IORING_OP_WRITE;
            sqe.fd = op.fd;
            sqe.off = op.offset + have[j];
            sqe.addr = reinterpret_cast<std::uintptr_t>(op.src + have[j]);
            sqe.len = static_cast<unsigned>(op.bytes - have[j]);
            sqe.user_data = j;
            sq_array_[entry] = entry;
            __atomic_store_n(sq_tail_, tail + 1, __ATOMIC_RELEASE);
        };
        const auto withdraw_unsubmitted = [&]() {
            const unsigned consumed = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
            const unsigned tail = __atomic_load_n(sq_tail_, __ATOMIC_ACQUIRE);
            for (unsigned item = consumed; item != tail; ++item) {
                const unsigned idx = sq_array_[item & *sq_mask_];
                const std::uint64_t data = entries_[idx].user_data;
                if ((data & kCancelCompletion) != 0) { continue; }
                const std::size_t j = static_cast<std::size_t>(data);
                if (!finished[j]) {
                    finished[j] = 1;
                    --active;
                }
            }
            __atomic_store_n(sq_tail_, consumed, __ATOMIC_RELEASE);
            ok = false;
        };
        for (std::size_t j = 0; j < n; ++j) { enqueue(j); }
        if (!flush_sq()) { withdraw_unsubmitted(); }
        while (active > 0) {
            for (;;) {
                const unsigned head = __atomic_load_n(cq_head_, __ATOMIC_ACQUIRE);
                const unsigned tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
                if (head != tail) { break; }
                const long r = ::syscall(__NR_io_uring_enter, ring_, 0, 1,
                                         IORING_ENTER_GETEVENTS, nullptr, 0);
                if (r < 0 && errno != EINTR) {
                    if (!cancel_issued) {
                        for (std::size_t j = 0; j < n; ++j) {
                            if (finished[j]) { continue; }
                            const unsigned tail = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);
                            const unsigned entry = tail & *sq_mask_;
                            io_uring_sqe& sqe = entries_[entry];
                            sqe = {};
                            sqe.opcode = IORING_OP_ASYNC_CANCEL;
                            sqe.addr = j;
                            sqe.user_data = kCancelCompletion | j;
                            sq_array_[entry] = entry;
                            __atomic_store_n(sq_tail_, tail + 1, __ATOMIC_RELEASE);
                        }
                        if (!flush_sq()) { withdraw_unsubmitted(); }
                        cancel_issued = true;
                    }
                    std::this_thread::yield();
                }
            }
            bool need_flush = false;
            for (;;) {
                const unsigned head = __atomic_load_n(cq_head_, __ATOMIC_ACQUIRE);
                const unsigned tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
                if (head == tail) { break; }
                const auto cqe = completions_[head & *cq_mask_];
                __atomic_store_n(cq_head_, head + 1, __ATOMIC_RELEASE);
                if ((cqe.user_data & kCancelCompletion) != 0) { continue; }
                const std::size_t j = static_cast<std::size_t>(cqe.user_data);
                if (finished[j]) { continue; }
                if (cqe.res > 0) {
                    have[j] += static_cast<std::size_t>(cqe.res);
                    if (have[j] >= ops[base + j].bytes) {
                        finished[j] = 1;
                        --active;
                    } else {
                        enqueue(j);
                        need_flush = true;
                    }
                } else {
                    finished[j] = 1;
                    --active;
                    ok = false;
                }
            }
            if (need_flush && !flush_sq()) { withdraw_unsubmitted(); }
        }
        return ok;
    }

    std::size_t depth_          = 0;
    bool ready_                 = false;
    int ring_                   = -1;
    std::size_t sq_bytes_       = 0, cq_bytes_ = 0, entries_bytes_ = 0;
    void* sq_map_               = nullptr;
    void* cq_map_               = nullptr;
    void* entries_map_          = nullptr;
    unsigned* sq_head_          = nullptr;
    unsigned* sq_tail_          = nullptr;
    unsigned* sq_mask_          = nullptr;
    unsigned* sq_array_         = nullptr;
    unsigned* cq_head_          = nullptr;
    unsigned* cq_tail_          = nullptr;
    unsigned* cq_mask_          = nullptr;
    io_uring_sqe* entries_      = nullptr;
    io_uring_cqe* completions_  = nullptr;
};
#else
struct WriteOp {
    int fd               = -1;
    std::uint64_t offset = 0;
    const unsigned char* src = nullptr;
    std::size_t bytes    = 0;
};
class WriteRing {
public:
    explicit WriteRing(std::size_t) {}
    [[nodiscard]] bool ready() const noexcept { return false; }
    bool write_all(const std::vector<WriteOp>&) { return false; }
};
#endif

} // namespace

std::size_t qsa_ssd_hot_map_bytes(std::int32_t blocks, std::int32_t slots,
                                  std::int32_t flush_capacity) {
    if (blocks <= 0 || slots <= 0 || flush_capacity <= 0) {
        throw std::invalid_argument("qsa_ssd_hot_map: blocks, slots and flush capacity must be positive");
    }
    const auto words = [](std::int64_t n) { return align_up(static_cast<std::size_t>(n) * 4, kAlign); };
    return words(blocks) + 11 * words(slots) + words(kQsaSsdControlWords) +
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
    map.slot_visited   = take(slots);
    map.slot_prev      = reinterpret_cast<std::int32_t*>(take(slots));
    map.slot_next      = reinterpret_cast<std::int32_t*>(take(slots));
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
// and only clears it after the event completes. Host workers skip busy layers. This replaces a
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
    PinnedHostBuffer* append_state_buf = nullptr;
    std::int32_t* token_slots          = nullptr;
    int fd          = -1;
    int file_index  = 0;
    std::string path;
    std::mutex mutex;
    std::condition_variable cv;
    std::int32_t pending_slot = -1; // main thread only
    std::uint64_t flushed_blocks = 0; // under mutex
    cudaEvent_t kernel_event = nullptr;
    std::atomic<bool> kernel_busy{false};
    // Set by a wide prefill append: after the append kernel's event retires, no other kernel of
    // this busy window reads the hot map (resolve/seal only follow narrow calls), so the writer
    // may clear kernel_busy itself and flush the layer concurrently with the remaining compute.
    bool kernel_map_only = false;
    // Host-only state. `slot_writing[slot]` pins a slot whose record the writer is copying or
    // writing to the file, so CLOCK eviction leaves it alone; `writes_pending` counts those
    // entries so reset_layer can wait for them; `host_io_busy` serializes reader claims on the
    // layer while the layer mutex is released around I/O.
    std::vector<std::uint8_t> slot_writing;
    int writes_pending = 0;
    bool host_io_busy  = false;
    bool resetting     = false;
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
    std::memset(m.slot_visited, 0, static_cast<std::size_t>(m.slots) * sizeof(std::uint32_t));
    std::memset(m.slot_prev, 0xFF, static_cast<std::size_t>(m.slots) * sizeof(std::int32_t));
    std::memset(m.slot_next, 0xFF, static_cast<std::size_t>(m.slots) * sizeof(std::int32_t));
    for (std::int32_t i = 0; i < m.slots; ++i) { m.free_slots[i] = i; }
    std::memset(m.control, 0, kQsaSsdControlWords * sizeof(std::int32_t));
    m.control[kQsaSsdFreeCount]     = m.slots;
    m.control[kQsaSsdFrontierBlock] = -1;
    m.control[kQsaSsdError]         = 0;
    m.control[kQsaSsdFlushHead]     = 0;
    m.control[kQsaSsdFlushTail]     = 0;
    m.control[kQsaSsdSieveHead]     = -1;
    m.control[kQsaSsdSieveTail]     = -1;
    m.control[kQsaSsdSieveHand]     = -1;
    layer.writes_pending            = 0;
    layer.host_io_busy              = false;
    std::fill(layer.slot_writing.begin(), layer.slot_writing.end(), std::uint8_t{0});
}

// SIEVE FIFO helpers (called under L.mutex, with no append kernel running on the layer). The
// list runs head (newest inserted slot) -> tail (oldest); `prev` points toward the head and
// `next` toward the tail. Hits only set `slot_visited`; the eviction hand scans from the tail
// toward the head, clearing visited bits and evicting the first unvisited eligible slot.
void sieve_insert_locked(QsaSsdHotMap& m, int slot) {
    m.slot_visited[slot] = 0;
    m.slot_prev[slot]    = -1;
    const int head       = load_acquire(&m.control[kQsaSsdSieveHead]);
    m.slot_next[slot]    = head;
    if (head >= 0) {
        m.slot_prev[head] = slot;
    } else {
        store_release(&m.control[kQsaSsdSieveTail], slot);
    }
    store_release(&m.control[kQsaSsdSieveHead], slot);
}

void sieve_remove_locked(QsaSsdHotMap& m, int slot) {
    const int prev = m.slot_prev[slot];
    const int next = m.slot_next[slot];
    if (prev >= 0) {
        m.slot_next[prev] = next;
    } else {
        store_release(&m.control[kQsaSsdSieveHead], next);
    }
    if (next >= 0) {
        m.slot_prev[next] = prev;
    } else {
        store_release(&m.control[kQsaSsdSieveTail], prev);
    }
    m.slot_prev[slot]    = -1;
    m.slot_next[slot]    = -1;
    m.slot_visited[slot] = 0;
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
    std::unique_ptr<PinnedHostBuffer> request_buffer;
    std::unique_ptr<FileReadQueue> prefill_queue;
    std::vector<std::unique_ptr<FileReadQueue>> reader_queues;
    std::vector<std::filesystem::path> paths;
    std::vector<unsigned char> scratch;
    std::vector<std::thread> readers;
    std::thread writer;
    std::atomic<bool> stop{false};
    Stats stats;
    std::mutex stats_mutex;
    // Prefill: two bounded pinned read slots feed the GPU gather directly. A slot and its hot
    // layer stay pinned until the gather event retires.
    enum class GatherState { Empty, Preparing, Ready, Gathering, Releasing, Failed };
    struct GatherSlot {
        std::unique_ptr<PinnedHostBuffer> read_buffer;
        PinnedHostBuffer* sources_buf = nullptr;
        const unsigned char** sources = nullptr;
        cudaEvent_t event = nullptr;
        Layer* pinned_layer = nullptr;
        GatherState state = GatherState::Empty;
        std::uint32_t lane = 0;
        std::uint32_t layer = 0;
        std::uint32_t first_position = 0;
        std::uint32_t block_begin = 0;
        std::exception_ptr error;
    };
    struct HistoryRequest {
        std::uint32_t lane = 0;
        std::uint32_t layer = 0;
        std::uint32_t first_position = 0;
        std::uint32_t block_begin = 0;
    };
    std::array<std::unique_ptr<GatherSlot>, 2> gather_slots;
    std::size_t gather_next = 0;
    std::deque<HistoryRequest> gather_requests;
    std::mutex gather_mutex;
    std::condition_variable gather_cv;
    std::thread gather_worker;
    // Writer: coalesced flush batches and deferred metadata commits (when a layer's append kernel
    // is still running when the write completes).
    AlignedBuffer write_buffer;
    WriteRing write_ring{kWriteRingDepth};
    struct FlushItem {
        Layer* L = nullptr;
        int block = 0;
        int slot  = 0;
        std::uint32_t gen = 0;
    };
    struct PendingCommit {
        Layer* L = nullptr;
        int block = 0;
        int slot  = 0;
        std::uint32_t gen = 0;
        bool ok   = false;
    };
    std::vector<FlushItem> pending_items;
    std::vector<PendingCommit> deferred_commits;
    std::size_t writer_cursor = 0;
    std::uint32_t reader_count = 2;

    ~Impl() { shutdown(); }

    void shutdown() noexcept {
        stop.store(true, std::memory_order_release);
        gather_cv.notify_all();
        for (auto& t : readers) {
            if (t.joinable()) {
                try { t.join(); } catch (...) {}
            }
        }
        if (writer.joinable()) {
            try { writer.join(); } catch (...) {}
        }
        if (gather_worker.joinable()) {
            try { gather_worker.join(); } catch (...) {}
        }
        reader_queues.clear();
        prefill_queue.reset();
        for (auto& slot : gather_slots) {
            if (!slot) { continue; }
            if (slot->state != GatherState::Empty) {
                try { release_gather(*slot); } catch (...) {}
            }
            if (slot->event != nullptr) {
                (void)cudaEventDestroy(slot->event);
                slot->event = nullptr;
            }
        }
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
        if (lane >= config.lanes || layer < config.first_layer || layer >= config.layers) {
            throw std::out_of_range("QSA SSD layer is out of range");
        }
        return *layers[static_cast<std::size_t>(lane) * layers_per_lane +
                       (layer - config.first_layer)];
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

    void release_gather(GatherSlot& slot) {
        std::unique_lock<std::mutex> lock(gather_mutex);
        gather_cv.wait(lock, [&] {
            return slot.state != GatherState::Preparing && slot.state != GatherState::Releasing;
        });
        if (slot.state == GatherState::Empty) { return; }
        const bool gathering = slot.state == GatherState::Gathering;
        if (gathering) { slot.state = GatherState::Releasing; }
        Layer* layer = slot.pinned_layer;
        lock.unlock();
        if (gathering) { CUDA_CHECK(cudaEventSynchronize(slot.event)); }
        if (layer != nullptr) {
            std::lock_guard<std::mutex> layer_lock(layer->mutex);
            layer->host_io_busy = false;
            layer->cv.notify_all();
        }
        lock.lock();
        slot.pinned_layer = nullptr;
        slot.state = GatherState::Empty;
        slot.error = nullptr;
        lock.unlock();
        gather_cv.notify_all();
    }

    void wait_gather_for_layer(Layer& L) {
        for (auto& slot : gather_slots) {
            if (!slot) { continue; }
            bool matches = false;
            {
                std::lock_guard<std::mutex> lock(gather_mutex);
                matches = slot->state != GatherState::Empty && slot->pinned_layer == &L;
            }
            if (matches) { release_gather(*slot); }
        }
    }

    // Frees one clean slot and returns it, or -1. Dirty slots are left for the writer: they are
    // still mapped (hits) until their flush ring entry retires, and once clean they can be
    // evicted without any I/O on the caller's path. Called under L.mutex with no append kernel.
    // SIEVE eviction: scan from the hand toward the head (oldest -> newest); visited slots get
    // one second chance (bit cleared), the first unvisited eligible slot is evicted. Slots that
    // cannot be evicted right now (busy, being written, dirty, frontier guard, mid-record,
    // referenced by this round) are skipped without touching their visited bit.
    int evict_one(Layer& L, std::uint32_t round) {
        auto& m = L.map;
        const int frontier = load_acquire(&m.control[kQsaSsdFrontierBlock]);
        int hand           = load_acquire(&m.control[kQsaSsdSieveHand]);
        const int limit    = m.slots * 2 + 8;
        for (int tries = 0; tries < limit; ++tries) {
            if (hand < 0) {
                hand = load_acquire(&m.control[kQsaSsdSieveTail]);
                if (hand < 0) {
                    store_release(&m.control[kQsaSsdSieveHand], -1);
                    return -1;
                }
            }
            const int slot = hand;
            const int next = m.slot_prev[slot]; // toward the head; -1 wraps to the tail
            const int b    = m.slot_block[slot];
            if (b < 0 || load_acquire_u(&m.slot_ref[slot]) == round ||
                load_acquire_u(&m.slot_busy[slot]) != 0 || L.slot_writing[slot] != 0 ||
                m.slot_high[slot] != 3 || load_acquire_u(&m.slot_dirty[slot]) != 0 ||
                (frontier >= 0 && b + kEvictGuardBlocks > frontier)) {
                hand = next;
                continue;
            }
            if (load_acquire_u(&m.slot_visited[slot]) != 0) {
                store_release_u(&m.slot_visited[slot], 0);
                hand = next;
                continue;
            }
            store_release(&m.table[b], -1);
            m.slot_block[slot]    = -1;
            m.slot_complete[slot] = 0;
            m.slot_high[slot]     = 0;
            m.slot_dirty[slot]    = 0;
            m.slot_busy[slot]     = 0;
            sieve_remove_locked(m, slot);
            store_release(&m.control[kQsaSsdSieveHand], next);
            {
                std::lock_guard<std::mutex> lock(stats_mutex);
                ++stats.evictions;
            }
            return slot;
        }
        store_release(&m.control[kQsaSsdSieveHand], hand);
        return -1;
    }

    bool has_flushable_locked(Layer& L) const {
        const auto& m = L.map;
        for (int slot = 0; slot < m.slots; ++slot) {
            if (m.slot_block[slot] < 0) { continue; }
            if (L.slot_writing[slot] != 0) { return true; }
            if (load_acquire_u(&m.slot_dirty[slot]) != 0 &&
                load_acquire_u(&m.slot_busy[slot]) == 0 && m.slot_high[slot] == 3) {
                return true;
            }
        }
        return false;
    }

    // Called under L.mutex with a unique_lock so waiting for the writer releases the layer.
    int acquire_slot_locked(std::unique_lock<std::mutex>& lock, Layer& L, std::uint32_t round) {
        auto& m = L.map;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
        for (;;) {
            const int fc = load_acquire(&m.control[kQsaSsdFreeCount]);
            if (fc > 0) {
                const int slot = m.free_slots[fc - 1];
                store_release(&m.control[kQsaSsdFreeCount], fc - 1);
                return slot;
            }
            const int slot = evict_one(L, round);
            if (slot >= 0) { return slot; }
            if (load_acquire(&m.control[kQsaSsdError]) != 0 ||
                !has_flushable_locked(L) || stop.load(std::memory_order_acquire)) {
                return -1;
            }
            if (std::chrono::steady_clock::now() > deadline) {
                throw std::runtime_error("QSA SSD flush writer timed out acquiring a hot slot");
            }
            L.cv.wait_for(lock, std::chrono::milliseconds(1));
        }
    }

    // Called under L.mutex with a unique_lock. Evicts clean slots into the free stack; if the
    // remaining candidates are dirty, waits for the writer to flush them (releasing the lock).
    void ensure_free_locked(std::unique_lock<std::mutex>& lock, Layer& L, int needed) {
        auto& m = L.map;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
        while (load_acquire(&m.control[kQsaSsdFreeCount]) < needed) {
            const std::uint32_t current =
                static_cast<std::uint32_t>(load_acquire(&m.control[kQsaSsdRound]));
            const std::uint32_t round = current == 0 ? kNoRefRound : current;
            const int slot = evict_one(L, round);
            if (slot >= 0) {
                push_free_locked(L, slot);
                continue;
            }
            if (load_acquire(&m.control[kQsaSsdError]) != 0 ||
                !has_flushable_locked(L) || stop.load(std::memory_order_acquire)) {
                throw std::runtime_error(
                    "QSA SSD hot pool has no evictable slot (all referenced or guarded)");
            }
            if (std::chrono::steady_clock::now() > deadline) {
                throw std::runtime_error("QSA SSD flush writer timed out freeing hot slots");
            }
            L.cv.wait_for(lock, std::chrono::milliseconds(1));
        }
    }

    // ------------------------------------------------------------------------------------
    // Writer thread: drains GPU flush rings with coalesced, batched writes.
    // ------------------------------------------------------------------------------------
    bool commit_items(std::vector<PendingCommit>& commits) {
        if (commits.empty()) { return false; }
        std::sort(commits.begin(), commits.end(), [](const PendingCommit& a, const PendingCommit& b) {
            if (a.L != b.L) { return a.L < b.L; }
            return a.block < b.block;
        });
        std::vector<PendingCommit> remaining;
        bool committed_any = false;
        std::size_t i = 0;
        while (i < commits.size()) {
            std::size_t j = i;
            Layer* L = commits[i].L;
            while (j < commits.size() && commits[j].L == L) { ++j; }
            std::lock_guard<std::mutex> lock(L->mutex);
            if (L->kernel_busy.load(std::memory_order_acquire)) {
                if (L->kernel_map_only) {
                    wait_kernel(*L);
                } else {
                    for (std::size_t k = i; k < j; ++k) { remaining.push_back(commits[k]); }
                    i = j;
                    continue;
                }
            }
            auto& m = L->map;
            bool notify = false;
            for (std::size_t k = i; k < j; ++k) {
                const PendingCommit& c = commits[k];
                const int slot = c.slot;
                if (c.ok) {
                    if (m.table[c.block] == slot && m.slot_block[slot] == c.block &&
                        m.slot_gen[slot] == c.gen) {
                        store_release_u(&m.slot_dirty[slot], 0);
                        m.slot_complete[slot] = 1;
                        if (static_cast<std::uint64_t>(c.block) + 1 > L->flushed_blocks) {
                            L->flushed_blocks = static_cast<std::uint64_t>(c.block) + 1;
                        }
                        {
                            std::lock_guard<std::mutex> lock_stats(stats_mutex);
                            ++stats.flushed_blocks;
                        }
                    }
                } else {
                    // Keep the slot reusable so callers see the sticky error instead of hanging.
                    if (m.table[c.block] == slot && m.slot_block[slot] == c.block &&
                        m.slot_gen[slot] == c.gen) {
                        store_release_u(&m.slot_dirty[slot], 0);
                    }
                    store_release(&m.control[kQsaSsdError], 3);
                }
                L->slot_writing[slot] = 0;
                --L->writes_pending;
                notify = true;
            }
            if (notify) { L->cv.notify_all(); }
            committed_any = true;
            i = j;
        }
        commits = std::move(remaining);
        return committed_any;
    }

    void writer_main() {
        const std::size_t max_blocks = std::max<std::size_t>(
            1, write_buffer.bytes / std::max<std::uint64_t>(1, layout.record_bytes));
        const std::size_t max_run_blocks = std::max<std::size_t>(
            1, kPrefillMaxRunBytes / std::max<std::uint64_t>(1, layout.record_bytes));
        const std::size_t record_bytes = static_cast<std::size_t>(layout.record_bytes);
        while (!stop.load(std::memory_order_acquire)) {
            bool did = false;
            if (!deferred_commits.empty()) {
                if (commit_items(deferred_commits)) { did = true; }
            }
            if (pending_items.size() < max_blocks && !layers.empty()) {
                const std::size_t layer_count = layers.size();
                for (std::size_t pass = 0; pass < layer_count && pending_items.size() < max_blocks;
                     ++pass) {
                    Layer& L = *layers[(writer_cursor + pass) % layer_count];
                    std::unique_lock<std::mutex> lock(L.mutex, std::try_to_lock);
                    if (!lock.owns_lock()) { continue; }
                    if (L.resetting) { continue; }
                    if (L.kernel_busy.load(std::memory_order_acquire)) {
                        if (!L.kernel_map_only) { continue; }
                        wait_kernel(L);
                    }
                    auto& m = L.map;
                    int head = load_acquire(&m.control[kQsaSsdFlushHead]);
                    const int tail = load_acquire(&m.control[kQsaSsdFlushTail]);
                    bool advanced = false;
                    while (head != tail && pending_items.size() < max_blocks) {
                        const int at = head % m.flush_capacity;
                        const std::uint32_t b   = m.flush_entries[at * 3 + 0];
                        const std::uint32_t s   = m.flush_entries[at * 3 + 1];
                        const std::uint32_t gen = m.flush_entries[at * 3 + 2];
                        ++head;
                        advanced = true;
                        if (b >= static_cast<std::uint32_t>(m.blocks) ||
                            s >= static_cast<std::uint32_t>(m.slots)) {
                            continue;
                        }
                        const int slot = static_cast<int>(s);
                        if (m.table[b] == slot && m.slot_block[slot] == static_cast<int>(b) &&
                            m.slot_gen[slot] == gen &&
                            load_acquire_u(&m.slot_dirty[slot]) != 0 &&
                            L.slot_writing[slot] == 0) {
                            L.slot_writing[slot] = 1;
                            ++L.writes_pending;
                            pending_items.push_back(
                                FlushItem{&L, static_cast<int>(b), slot, gen});
                        }
                    }
                    if (advanced) {
                        store_release(&m.control[kQsaSsdFlushHead], head);
                        did = true;
                    }
                }
                writer_cursor = layer_count == 0 ? 0 : (writer_cursor + 1) % layer_count;
            }
            if (!pending_items.empty()) {
                const std::size_t take = std::min(pending_items.size(), max_blocks);
                std::vector<FlushItem> batch(pending_items.begin(),
                                             pending_items.begin() + take);
                pending_items.erase(pending_items.begin(), pending_items.begin() + take);
                std::sort(batch.begin(), batch.end(), [](const FlushItem& a, const FlushItem& b) {
                    if (a.L != b.L) { return a.L < b.L; }
                    return a.block < b.block;
                });
                std::vector<WriteOp> ops;
                ops.reserve(batch.size());
                std::size_t cursor_bytes = 0;
                std::size_t i = 0;
                while (i < batch.size()) {
                    const FlushItem& first = batch[i];
                    std::size_t j = i + 1;
                    while (j < batch.size() && batch[j].L == first.L &&
                           batch[j].block == batch[i].block + static_cast<int>(j - i) &&
                           (j - i) < max_run_blocks) {
                        ++j;
                    }
                    const std::size_t count = j - i;
                    for (std::size_t k = i; k < j; ++k) {
                        const FlushItem& item = batch[k];
                        const unsigned char* src =
                            first.L->hot_base +
                            static_cast<std::uint64_t>(item.slot) * record_bytes;
                        std::memcpy(write_buffer.data + cursor_bytes +
                                        (k - i) * record_bytes,
                                    src, record_bytes);
                    }
                    WriteOp op;
                    op.fd = first.L->fd;
                    op.offset = static_cast<std::uint64_t>(first.block) * record_bytes;
                    op.src = write_buffer.data + cursor_bytes;
                    op.bytes = count * record_bytes;
                    ops.push_back(op);
                    cursor_bytes += count * record_bytes;
                    i = j;
                }
                const bool ok = write_ring.write_all(ops);
                std::vector<PendingCommit> commits;
                commits.reserve(batch.size());
                for (const FlushItem& item : batch) {
                    commits.push_back(PendingCommit{item.L, item.block, item.slot, item.gen, ok});
                }
                (void)commit_items(commits);
                deferred_commits.insert(deferred_commits.end(), commits.begin(), commits.end());
                did = true;
            }
            if (!did) { std::this_thread::sleep_for(std::chrono::microseconds(100)); }
        }
    }

    // ------------------------------------------------------------------------------------
    // Reader workers: claim prefetch requests, read missing blocks without the layer lock,
    // then publish the hot slots.
    // ------------------------------------------------------------------------------------
    struct Claimed {
        Layer* L           = nullptr;
        RequestSlot* slot  = nullptr;
        std::uint32_t lane = 0;
        std::uint32_t layer = 0;
        int tokens         = 0;
        int first          = 0;
        int error          = 0;
        std::uint64_t hits = 0;
        std::vector<int> blocks;
        std::vector<int> slots;
        std::chrono::steady_clock::time_point started;
    };

    bool claim_request(RequestSlot* slot, Claimed& c) {
        c.slot = slot;
        c.lane = slot->lane;
        c.layer = slot->layer;
        c.tokens = static_cast<int>(slot->tokens);
        c.first = slot->first;
        c.started = std::chrono::steady_clock::now();
        try {
            Layer& L = layer_at(c.lane, c.layer);
            c.L = &L;
            std::unique_lock<std::mutex> lock(L.mutex);
            if (L.kernel_busy.load(std::memory_order_acquire) || L.host_io_busy || L.resetting) {
                return false;
            }
            L.host_io_busy = true;
            auto& m = L.map;
            if (load_acquire(&m.control[kQsaSsdError]) != 0) {
                c.error = 2;
            } else {
                const int frontier = load_acquire(&m.control[kQsaSsdFrontierBlock]);
                const int low  = c.first >> 2;
                const int high = (c.first + c.tokens - 1) >> 2;
                const std::uint32_t round =
                    static_cast<std::uint32_t>(++m.control[kQsaSsdRound]);
                const std::uint32_t count = slot->count;
                c.blocks.reserve(count);
                c.slots.reserve(count);
                for (std::uint32_t i = 0; i < count && c.error == 0; ++i) {
                    const int b = slot->ids[i];
                    if (b < 0 || b >= m.blocks) { continue; }
                    if (b >= low && b <= high) { continue; }
                    int value = load_acquire(&m.table[b]);
                    if (value >= 0) {
                        store_release_u(&m.slot_ref[value], round);
                        store_release_u(&m.slot_visited[value], 1u);
                        ++c.hits;
                        continue;
                    }
                    if (value == -2) { continue; }
                    if (b >= frontier) {
                        c.error = 4; // block neither resident nor appended yet
                        break;
                    }
                    if (!__atomic_compare_exchange_n(&m.table[b], &value, -2, false,
                                                     __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                        if (value >= 0) {
                            store_release_u(&m.slot_ref[value], round);
                            store_release_u(&m.slot_visited[value], 1u);
                            ++c.hits;
                        }
                        continue;
                    }
                    const int hot_slot = acquire_slot_locked(lock, L, round);
                    if (hot_slot < 0) {
                        store_release(&m.table[b], -1);
                        c.error = 5; // no evictable slot
                        break;
                    }
                    m.slot_block[hot_slot]    = b;
                    m.slot_dirty[hot_slot]    = 0;
                    m.slot_complete[hot_slot] = 0;
                    m.slot_high[hot_slot]     = 0;
                    m.slot_busy[hot_slot]     = 1;
                    ++m.slot_gen[hot_slot];
                    store_release_u(&m.slot_ref[hot_slot], round);
                    c.blocks.push_back(b);
                    c.slots.push_back(hot_slot);
                }
                if (c.error != 0) {
                    // Roll back every block claimed before the failure.
                    for (std::size_t i = 0; i < c.blocks.size(); ++i) {
                        const int b = c.blocks[i];
                        if (load_acquire(&m.table[b]) == -2) { store_release(&m.table[b], -1); }
                        const int hot_slot = c.slots[i];
                        m.slot_block[hot_slot]    = -1;
                        m.slot_dirty[hot_slot]    = 0;
                        m.slot_complete[hot_slot] = 0;
                        m.slot_high[hot_slot]     = 0;
                        m.slot_busy[hot_slot]     = 0;
                        push_free_locked(L, hot_slot);
                    }
                    c.blocks.clear();
                    c.slots.clear();
                }
            }
        } catch (const std::exception&) {
            c.error = 7;
        }
        return true;
    }

    void finish_claim(Claimed& c, bool read_ok) {
        if (c.error == 0 && !read_ok) { c.error = 6; }
        Layer& L = *c.L;
        {
            std::lock_guard<std::mutex> lock(L.mutex);
            auto& m = L.map;
            if (c.error == 0) {
                for (std::size_t i = 0; i < c.blocks.size(); ++i) {
                    const int b = c.blocks[i];
                    const int hot_slot = c.slots[i];
                    m.slot_block[hot_slot]    = b;
                    m.slot_dirty[hot_slot]    = 0;
                    m.slot_complete[hot_slot] = 1;
                    m.slot_high[hot_slot]     = 3;
                    m.slot_busy[hot_slot]     = 0;
                    store_release(&m.table[b], hot_slot);
                    sieve_insert_locked(m, hot_slot);
                }
            } else if (c.error == 6 || c.error == 7) {
                for (std::size_t i = 0; i < c.blocks.size(); ++i) {
                    const int b = c.blocks[i];
                    if (load_acquire(&m.table[b]) == -2) { store_release(&m.table[b], -1); }
                    const int hot_slot = c.slots[i];
                    m.slot_block[hot_slot]    = -1;
                    m.slot_dirty[hot_slot]    = 0;
                    m.slot_complete[hot_slot] = 0;
                    m.slot_high[hot_slot]     = 0;
                    m.slot_busy[hot_slot]     = 0;
                    push_free_locked(L, hot_slot);
                }
                store_release(&m.control[kQsaSsdError], c.error);
            } else if (c.error != 2) {
                store_release(&m.control[kQsaSsdError], c.error);
            }
            L.host_io_busy = false;
            L.cv.notify_all();
        }
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 std::chrono::steady_clock::now() - c.started)
                                 .count();
        {
            std::lock_guard<std::mutex> lock_stats(stats_mutex);
            ++stats.prefetch_requests;
            stats.prefetch_blocks += c.blocks.size();
            stats.prefetch_hits += c.hits;
            stats.prefetch_ns += static_cast<std::uint64_t>(elapsed);
        }
        c.slot->error = c.error;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        __atomic_store_n(&c.slot->state, 3u, __ATOMIC_RELEASE);
    }

    void reader_main(std::size_t index) {
        FileReadQueue* const queue = reader_queues[index].get();
        std::vector<Claimed> batch;
        std::vector<QueuedFileRead> reads;
        while (!stop.load(std::memory_order_acquire)) {
            batch.clear();
            for (int i = 0; i < kRequestSlots && batch.size() < 16; ++i) {
                RequestSlot* slot = slot_at(i);
                std::uint32_t expected = 2u;
                if (!__atomic_compare_exchange_n(&slot->state, &expected, kSlotClaimed, false,
                                                 __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                    continue;
                }
                Claimed c;
                if (!claim_request(slot, c)) {
                    __atomic_store_n(&slot->state, 2u, __ATOMIC_RELEASE);
                    continue;
                }
                if (c.L == nullptr) {
                    slot->error = 7;
                    __atomic_thread_fence(__ATOMIC_RELEASE);
                    __atomic_store_n(&slot->state, 3u, __ATOMIC_RELEASE);
                    continue;
                }
                batch.push_back(std::move(c));
            }
            if (batch.empty()) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
                continue;
            }
            reads.clear();
            if (queue != nullptr) {
                for (const Claimed& c : batch) {
                    if (c.error != 0) { continue; }
                    const std::uint64_t record_bytes = c.L->layout.record_bytes;
                    for (std::size_t j = 0; j < c.blocks.size(); ++j) {
                        const std::uint64_t offset =
                            static_cast<std::uint64_t>(c.blocks[j]) * record_bytes;
                        auto* destination = reinterpret_cast<std::uint8_t*>(
                            c.L->hot_base +
                            static_cast<std::uint64_t>(c.slots[j]) * record_bytes);
                        reads.push_back(QueuedFileRead{
                            static_cast<std::size_t>(c.L->file_index), offset,
                            std::span<std::uint8_t>(destination,
                                                    static_cast<std::size_t>(record_bytes))});
                    }
                }
            }
            bool read_ok = true;
            if (!reads.empty()) {
                // Keep each destination independent, but present near-sequential offsets to the
                // NVMe queue instead of the indexer's score order and the mailbox lane order.
                std::sort(reads.begin(), reads.end(), [](const QueuedFileRead& a,
                                                         const QueuedFileRead& b) {
                    if (a.file != b.file) { return a.file < b.file; }
                    return a.offset < b.offset;
                });
                try {
                    queue->read(reads);
                } catch (const std::exception&) {
                    read_ok = false;
                }
            } else {
                for (const Claimed& c : batch) {
                    if (c.error != 0) { continue; }
                    const std::uint64_t record_bytes = c.L->layout.record_bytes;
                    for (std::size_t j = 0; j < c.blocks.size(); ++j) {
                        const std::uint64_t offset =
                            static_cast<std::uint64_t>(c.blocks[j]) * record_bytes;
                        void* destination =
                            c.L->hot_base +
                            static_cast<std::uint64_t>(c.slots[j]) * record_bytes;
                        if (!pread_all(c.L->fd, destination, record_bytes, offset)) {
                            read_ok = false;
                            break;
                        }
                    }
                    if (!read_ok) { break; }
                }
            }
            for (Claimed& c : batch) { finish_claim(c, read_ok); }
        }
    }

    // ------------------------------------------------------------------------------------
    // Prefill history loader: coalesced batched O_DIRECT reads into an aligned buffer, then
    // scatter into the pinned staging layer.
    // ------------------------------------------------------------------------------------
    void prepare_history(GatherSlot& slot, std::uint32_t lane, std::uint32_t layer,
                         std::uint32_t first_position, std::uint32_t block_begin) {
        Layer& L = layer_at(lane, layer);
        slot.pinned_layer = &L;
        const std::uint64_t record_bytes = L.layout.record_bytes;
        const std::uint32_t used_blocks =
            (first_position + kQsaSsdBlockTokens - 1) / kQsaSsdBlockTokens;
        const std::uint32_t chunk_blocks = std::max<std::uint32_t>(
            1, kPrefillBufferBytes / record_bytes);
        const std::uint32_t limit = std::min({used_blocks, block_begin + chunk_blocks, blocks});
        int frontier = -1;
        std::unique_lock<std::mutex> lock(L.mutex);
        wait_kernel(L);
        const int err = load_acquire(&L.map.control[kQsaSsdError]);
        if (err != 0) {
            throw std::runtime_error("QSA SSD hot pool error (code " + std::to_string(err) +
                                     ") at lane " + std::to_string(lane) + ", layer " +
                                     std::to_string(layer));
        }
        L.host_io_busy = true;
        struct HostIoGuard {
            Layer& layer;
            std::unique_lock<std::mutex>& lock;
            bool active = true;
            ~HostIoGuard() {
                if (!active) { return; }
                if (!lock.owns_lock()) { lock.lock(); }
                layer.host_io_busy = false;
                lock.unlock();
                layer.cv.notify_all();
            }
        } host_io_guard{L, lock};
        {
            frontier = load_acquire(&L.map.control[kQsaSsdFrontierBlock]);
            for (std::uint32_t b = block_begin; b < limit; ++b) {
                const int hot_slot = load_acquire(&L.map.table[b]);
                if (hot_slot >= 0) {
                    store_release_u(&L.map.slot_visited[hot_slot], 1u);
                    slot.sources[b] = L.hot_base + static_cast<std::uint64_t>(hot_slot) * record_bytes;
                } else {
                    slot.sources[b] = nullptr;
                }
            }
        }
        lock.unlock();
        // The layer pin keeps every snapshotted hot slot resident until the GPU gather retires.
        for (std::uint32_t b = block_begin; b < limit; ++b) {
            if (slot.sources[b] == nullptr && static_cast<int>(b) >= frontier) {
                throw std::runtime_error("QSA SSD prefill history block " + std::to_string(b) +
                                         " is neither in the hot pool nor written to its file");
            }
        }
        int hits = 0;
        int reads = 0;
        for (std::uint32_t b = block_begin; b < limit; ++b) {
            if (slot.sources[b] != nullptr) { ++hits; }
        }
        // Missing blocks: coalesce consecutive runs up to kPrefillMaxRunBytes, fill the aligned
        // read buffer, and submit one io_uring batch per buffer fill.
        const std::size_t max_run_blocks = std::max<std::size_t>(
            1, kPrefillMaxRunBytes / static_cast<std::size_t>(record_bytes));
        struct PendingRun {
            std::uint32_t first_block = 0;
            std::uint32_t count       = 0;
            std::size_t buffer_off    = 0;
        };
        std::vector<PendingRun> group;
        std::vector<QueuedFileRead> reads_group;
        std::size_t cursor = 0;
        const auto flush_group = [&]() {
            if (group.empty()) { return; }
            bool ok = true;
            if (prefill_queue != nullptr) {
                try {
                    prefill_queue->read(reads_group);
                } catch (const std::exception&) {
                    ok = false;
                }
            } else {
                for (std::size_t g = 0; g < group.size(); ++g) {
                    const PendingRun& run = group[g];
                    if (!pread_all(L.fd, static_cast<unsigned char*>(slot.read_buffer->data()) + run.buffer_off,
                                   static_cast<std::size_t>(run.count) * record_bytes,
                                   static_cast<std::uint64_t>(run.first_block) * record_bytes)) {
                        ok = false;
                        break;
                    }
                }
            }
            if (!ok) {
                throw std::runtime_error("QSA SSD prefill history read failed at lane " +
                                         std::to_string(lane) + ", layer " +
                                         std::to_string(layer));
            }
            for (const PendingRun& run : group) {
                for (std::uint32_t j = 0; j < run.count; ++j) {
                    const std::uint32_t b = run.first_block + j;
                    slot.sources[b] = static_cast<const unsigned char*>(slot.read_buffer->data()) +
                                      run.buffer_off + static_cast<std::size_t>(j) * record_bytes;
                }
            }
            group.clear();
            reads_group.clear();
            cursor = 0;
        };
        for (std::uint32_t b = block_begin; b < limit;) {
            if (slot.sources[b] != nullptr) {
                ++b;
                continue;
            }
            std::uint32_t run_end = b + 1;
            while (run_end < limit && slot.sources[run_end] == nullptr &&
                   static_cast<std::size_t>(run_end - b) < max_run_blocks) {
                ++run_end;
            }
            const std::uint32_t run_count = run_end - b;
            const std::size_t run_bytes =
                static_cast<std::size_t>(run_count) * static_cast<std::size_t>(record_bytes);
            if (cursor + run_bytes > kPrefillBufferBytes || group.size() >= kPrefillMaxReads) {
                flush_group();
            }
            const std::size_t buffer_off = cursor;
            if (prefill_queue != nullptr) {
                reads_group.push_back(QueuedFileRead{
                    static_cast<std::size_t>(L.file_index),
                    static_cast<std::uint64_t>(b) * record_bytes,
                    std::span<std::uint8_t>(static_cast<std::uint8_t*>(slot.read_buffer->data()) + buffer_off,
                                            static_cast<std::size_t>(run_bytes))});
            }
            group.push_back(PendingRun{b, run_count, buffer_off});
            cursor += run_bytes;
            reads += static_cast<int>(run_count);
            b = run_end;
        }
        flush_group();
        host_io_guard.active = false;
        if (ssd_debug()) {
            std::fprintf(stderr,
                         "[ssd] load_history lane %u layer %u first %u used %u frontier %d hits %d reads %d\n",
                         lane, layer, first_position, used_blocks, frontier, hits, reads);
        }
    }

    void prefetch_history(std::uint32_t lane, std::uint32_t layer,
                          std::uint32_t first_position) {
        (void)layer_at(lane, layer);
        std::lock_guard<std::mutex> lock(gather_mutex);
        for (const auto& slot : gather_slots) {
            if (slot->state != GatherState::Empty && slot->lane == lane && slot->layer == layer &&
                slot->first_position == first_position && slot->block_begin == 0) {
                return;
            }
        }
        for (const HistoryRequest& request : gather_requests) {
            if (request.lane == lane && request.layer == layer &&
                request.first_position == first_position && request.block_begin == 0) {
                return;
            }
        }
        gather_requests.push_back(HistoryRequest{lane, layer, first_position, 0});
        gather_cv.notify_one();
    }

    GatherSlot& await_history(std::uint32_t lane, std::uint32_t layer,
                              std::uint32_t first_position, std::uint32_t block_begin) {
        std::unique_lock<std::mutex> lock(gather_mutex);
        const auto matching = [&] {
            for (std::size_t i = 0; i < gather_slots.size(); ++i) {
                GatherSlot& slot = *gather_slots[i];
                if (slot.state != GatherState::Empty && slot.lane == lane && slot.layer == layer &&
                    slot.first_position == first_position && slot.block_begin == block_begin) {
                    return static_cast<int>(i);
                }
            }
            return -1;
        };
        int index = matching();
        if (index < 0) {
            gather_requests.push_back(HistoryRequest{lane, layer, first_position, block_begin});
            gather_cv.notify_one();
        }
        gather_cv.wait(lock, [&] {
            const int current = matching();
            if (current < 0) { return false; }
            const GatherState state = gather_slots[current]->state;
            return state == GatherState::Ready || state == GatherState::Failed;
        });
        index = matching();
        GatherSlot& slot = *gather_slots[index];
        if (slot.state == GatherState::Failed) { std::rethrow_exception(slot.error); }
        return slot;
    }

    void gather_history(std::uint32_t lane, std::uint32_t layer, std::uint32_t first_position,
                        const PagedKVLayerView& destination, cudaStream_t stream) {
        Layer& L = layer_at(lane, layer);
        const std::uint32_t limit = std::min(
            (first_position + kQsaSsdBlockTokens - 1) / kQsaSsdBlockTokens, blocks);
        const std::uint32_t chunk_blocks = std::max<std::uint32_t>(
            1, kPrefillBufferBytes / L.layout.record_bytes);
        for (std::uint32_t begin = 0; begin < limit; begin += chunk_blocks) {
            GatherSlot& slot = await_history(lane, layer, first_position, begin);
            const std::uint32_t count = std::min(chunk_blocks, limit - begin);
            qsa_ssd_detail::launch_gather_bf16(slot.sources + begin, begin,
                                               static_cast<int>(count), L.layout,
                                               destination.k_pages.data,
                                               destination.v_pages.data, stream);
            CUDA_CHECK(cudaEventRecord(slot.event, stream));
            {
                std::lock_guard<std::mutex> lock(gather_mutex);
                slot.state = GatherState::Gathering;
            }
            gather_cv.notify_all();
        }
    }

    void gather_main() {
        for (;;) {
            HistoryRequest request;
            {
                std::unique_lock<std::mutex> lock(gather_mutex);
                gather_cv.wait(lock, [&] {
                    return stop.load(std::memory_order_acquire) || !gather_requests.empty();
                });
                if (stop.load(std::memory_order_acquire) && gather_requests.empty()) { return; }
                request = gather_requests.front();
                gather_requests.pop_front();
            }
            GatherSlot& slot = *gather_slots[gather_next];
            gather_next ^= 1u;
            {
                std::unique_lock<std::mutex> lock(gather_mutex);
                gather_cv.wait(lock, [&] {
                    return stop.load(std::memory_order_acquire) ||
                           (slot.state != GatherState::Preparing &&
                            slot.state != GatherState::Ready &&
                            slot.state != GatherState::Releasing);
                });
                if (stop.load(std::memory_order_acquire)) { return; }
            }
            release_gather(slot);
            {
                std::lock_guard<std::mutex> lock(gather_mutex);
                slot.lane = request.lane;
                slot.layer = request.layer;
                slot.first_position = request.first_position;
                slot.block_begin = request.block_begin;
                slot.state = GatherState::Preparing;
            }
            try {
                prepare_history(slot, request.lane, request.layer, request.first_position,
                                request.block_begin);
                std::lock_guard<std::mutex> lock(gather_mutex);
                slot.state = GatherState::Ready;
            } catch (...) {
                std::lock_guard<std::mutex> lock(gather_mutex);
                slot.error = std::current_exception();
                slot.state = GatherState::Failed;
            }
            gather_cv.notify_all();
        }
    }

    // ------------------------------------------------------------------------------------
    // Main-thread API helpers.
    // ------------------------------------------------------------------------------------
    void append_impl(const Tensor& k, const Tensor& v, const Tensor& positions, Layer& L,
                     cudaStream_t stream, bool map_only) {
        const int tokens = k.ne[2];
        // Keep a small slot margin for the frontier guard and the batch's reserved slots.
        const int slot_margin = 16;
        const int max_batch_tokens = std::max(
            64, std::min(kAppendBatchTokens,
                         static_cast<int>(L.map.slots - slot_margin) * 4));
        for (int offset = 0; offset < tokens; offset += max_batch_tokens) {
            const int batch = std::min(tokens - offset, max_batch_tokens);
            const int needed = (batch + 3) / 4 + 1;
            if (needed > kReservedSlots) {
                throw std::logic_error("QSA SSD append batch needs too many reserved slots");
            }
            const Tensor kb = k.slice(2, offset, batch);
            const Tensor vb = v.slice(2, offset, batch);
            const Tensor pb = positions.slice(0, offset, batch);
            wait_gather_for_layer(L);
            {
                std::unique_lock<std::mutex> lock(L.mutex);
                wait_kernel(L);
                while (L.host_io_busy) {
                    if (stop.load(std::memory_order_acquire)) {
                        throw std::runtime_error("QSA SSD tier is shutting down");
                    }
                    L.cv.wait_for(lock, std::chrono::milliseconds(1));
                }
                ensure_free_locked(lock, L, needed);
                const int fc = L.map.control[kQsaSsdFreeCount] - needed;
                if (fc < 0) { throw std::logic_error("QSA SSD free stack underflow"); }
                for (int i = 0; i < needed; ++i) { L.reserved[i] = L.map.free_slots[fc + i]; }
                store_release(&L.map.control[kQsaSsdFreeCount], fc);
                // Launch and record the event under the lock so the writer can safely sync the
                // event when it clears a map-only busy window.
                L.kernel_map_only = map_only;
                L.kernel_busy.store(true, std::memory_order_release);
                try {
                    if (batch <= qsa_ssd_detail::kAppendNarrowTokens) {
                        qsa_ssd_detail::launch_append_bf16(kb.data, vb.data, pb.data, batch, L.map,
                                                           L.layout, L.hot_base, L.reserved, needed,
                                                           stream);
                    } else {
                        qsa_ssd_detail::launch_append_bf16_wide(
                            kb.data, vb.data, pb.data, batch, L.map, L.layout, L.hot_base,
                            L.reserved, needed, L.token_slots, stream);
                    }
                    CUDA_CHECK(cudaEventRecord(L.kernel_event, stream));
                } catch (...) {
                    L.kernel_busy.store(false, std::memory_order_release);
                    throw;
                }
            }
            if (offset + batch < tokens) { wait_kernel(L); }
        }
    }
};

std::uint64_t QsaSsdTier::pinned_bytes(const Config& config, std::uint64_t* staging_bytes) {
    if (config.layers <= config.first_layer || config.first_layer == 0 || config.lanes == 0 ||
        config.host_resident_positions == 0 ||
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
        static_cast<std::uint64_t>(config.lanes) * (config.layers - config.first_layer);
    const std::uint64_t hot_bytes = regions * slots * layout.record_bytes;
    const std::uint64_t map_bytes =
        regions * qsa_ssd_hot_map_bytes(static_cast<std::int32_t>(blocks),
                                        static_cast<std::int32_t>(slots), kFlushCapacity);
    const std::uint64_t staging =
        2 * (kPrefillBufferBytes + blocks * sizeof(const unsigned char*));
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
    const std::uint64_t append_state_bytes =
        regions * (kAppendBatchTokens + 1) * sizeof(std::int32_t);
    if (staging_bytes != nullptr) { *staging_bytes = staging; }
    return hot_bytes + map_bytes + staging + request_bytes + append_state_bytes + (1ULL << 20);
}

QsaSsdTier::QsaSsdTier(const Config& config, std::vector<LayerInit> init_layers)
    : impl_(std::make_unique<Impl>()) {
    Impl& im = *impl_;
    im.config = config;
    if (config.layers <= config.first_layer || config.first_layer == 0 || config.lanes == 0 ||
        config.host_resident_positions == 0 ||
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
    im.layers_per_lane  = config.layers - config.first_layer;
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
            " is on tmpfs/ramfs; put it on the system ext4 disk (e.g., /var/tmp/ninfer-kv-ssd)");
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
    im.write_buffer.allocate(kWriteBufferBytes);
    im.paths.reserve(static_cast<std::size_t>(config.lanes) * im.layers_per_lane);
    im.layers.reserve(static_cast<std::size_t>(config.lanes) * im.layers_per_lane);
    for (std::uint32_t lane = 0; lane < config.lanes; ++lane) {
        for (std::uint32_t layer = config.first_layer; layer < config.layers; ++layer) {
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
            L->slot_writing.assign(im.slots, 0);
            init_hot_map(*L);
            im.buffers.push_back(
                std::make_unique<PinnedHostBuffer>(kReservedSlots * sizeof(std::int32_t)));
            L->reserve_buf = im.buffers.back().get();
            L->reserved = static_cast<std::int32_t*>(L->reserve_buf->data());
            std::memset(L->reserved, 0, kReservedSlots * sizeof(std::int32_t));
            im.buffers.push_back(std::make_unique<PinnedHostBuffer>(
                (kAppendBatchTokens + 1) * sizeof(std::int32_t)));
            L->append_state_buf = im.buffers.back().get();
            L->token_slots = static_cast<std::int32_t*>(L->append_state_buf->data());
            std::memset(L->token_slots, 0, (kAppendBatchTokens + 1) * sizeof(std::int32_t));
            CUDA_CHECK(cudaEventCreateWithFlags(&L->kernel_event, cudaEventDisableTiming));
            L->file_index = static_cast<int>(im.paths.size());
            L->path = (std::filesystem::path(config.directory) /
                       ("lane" + std::to_string(lane) + "_layer" + std::to_string(layer) + ".kv"))
                          .string();
            im.paths.push_back(L->path);
            im.layers.push_back(std::move(L));
        }
    }

    // Create/truncate the files, then open the shared read queues over them.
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
        im.prefill_queue = FileReadQueue::open(im.paths, im.direct_io, kFileReadDepth);
    } catch (const std::exception&) {
        im.prefill_queue.reset();
    }
    const char* const reader_env = std::getenv("NINFER_QSA_SSD_READERS");
    if (reader_env != nullptr) {
        const int parsed = std::atoi(reader_env);
        if (parsed >= 1 && parsed <= 16) { im.reader_count = static_cast<std::uint32_t>(parsed); }
    }
    for (std::uint32_t r = 0; r < im.reader_count; ++r) {
        std::unique_ptr<FileReadQueue> queue;
        try {
            queue = FileReadQueue::open(im.paths, im.direct_io, kFileReadDepth);
        } catch (const std::exception&) {
            queue.reset();
        }
        im.reader_queues.push_back(std::move(queue));
    }

    // Two bounded read slots feed GPU gathers directly into the caller's device staging layer.
    for (auto& slot : im.gather_slots) {
        slot = std::make_unique<QsaSsdTier::Impl::GatherSlot>();
        slot->read_buffer = std::make_unique<PinnedHostBuffer>(kPrefillBufferBytes);
        im.buffers.push_back(std::make_unique<PinnedHostBuffer>(im.blocks * sizeof(void*)));
        slot->sources_buf = im.buffers.back().get();
        slot->sources = static_cast<const unsigned char**>(slot->sources_buf->data());
        CUDA_CHECK(cudaEventCreateWithFlags(&slot->event, cudaEventDisableTiming));
    }

    const std::size_t request_bytes =
        static_cast<std::size_t>(kRequestSlots) * im.request_slot_bytes;
    im.request_buffer = std::make_unique<PinnedHostBuffer>(request_bytes);
    std::memset(im.request_buffer->data(), 0, request_bytes);

    im.gather_worker = std::thread([&im] { im.gather_main(); });
    im.writer = std::thread([&im] {
        try {
            im.writer_main();
        } catch (...) {
            for (auto& ptr : im.layers) {
                if (!ptr) { continue; }
                store_release(&ptr->map.control[kQsaSsdError], 7);
                ptr->cv.notify_all();
            }
        }
    });
    for (std::uint32_t r = 0; r < im.reader_count; ++r) {
        im.readers.emplace_back([&im, r] { im.reader_main(r); });
    }
}

QsaSsdTier::~QsaSsdTier() = default;

void QsaSsdTier::prefetch_history(std::uint32_t lane, std::uint32_t layer,
                                  std::uint32_t first_position) {
    impl_->prefetch_history(lane, layer, first_position);
}

void QsaSsdTier::gather_history(std::uint32_t lane, std::uint32_t layer,
                                std::uint32_t first_position,
                                const PagedKVLayerView& destination, cudaStream_t stream) {
    impl_->gather_history(lane, layer, first_position, destination, stream);
}

void QsaSsdTier::wait_prefetch(std::uint32_t lane, std::uint32_t layer) {
    Impl& im = *impl_;
    Layer& L = im.layer_at(lane, layer);
    const int index = L.pending_slot;
    if (index < 0) { return; }
    RequestSlot* slot = im.slot_at(index);
    const bool exposed_wait = __atomic_load_n(&slot->state, __ATOMIC_ACQUIRE) != 3u;
    const auto wait_started = std::chrono::steady_clock::now();
    struct WaitStats {
        Impl& impl;
        bool active;
        std::chrono::steady_clock::time_point started;
        ~WaitStats() {
            if (!active) { return; }
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now() - started)
                                     .count();
            std::lock_guard<std::mutex> lock(impl.stats_mutex);
            impl.stats.prefetch_wait_ns += static_cast<std::uint64_t>(elapsed);
        }
    } wait_stats{im, exposed_wait, wait_started};
    const auto deadline = wait_started + std::chrono::seconds(120);
    for (;;) {
        if (__atomic_load_n(&slot->state, __ATOMIC_ACQUIRE) == 3u) { break; }
        if (std::chrono::steady_clock::now() > deadline) {
            // Keep the mailbox claimed until its worker retires: freeing it here would let a new
            // request alias a slot the worker can still publish. The sticky layer error prevents
            // further use, and a later wait consumes the completed mailbox before reset fails.
            store_release(&L.map.control[kQsaSsdError], 8);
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
            case 8: what = "prefetch timed out; the lane must be reset before reuse"; break;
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
                        std::uint32_t lane, std::uint32_t layer, cudaStream_t stream,
                        bool map_only) {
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
    im.append_impl(k, v, positions, L, stream, map_only);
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
    im.wait_gather_for_layer(L);
    std::unique_lock<std::mutex> lock(L.mutex);
    im.wait_kernel(L);
    L.resetting = true;
    struct ResetGuard {
        Layer& layer;
        ~ResetGuard() {
            layer.resetting = false;
            layer.cv.notify_all();
        }
    } reset_guard{L};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    while (L.host_io_busy || L.writes_pending > 0) {
        if (std::chrono::steady_clock::now() > deadline ||
            im.stop.load(std::memory_order_acquire)) {
            throw std::runtime_error("QSA SSD reset timed out waiting for pending I/O");
        }
        L.cv.wait_for(lock, std::chrono::milliseconds(1));
    }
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
    for (std::uint32_t layer = im.config.first_layer; layer < im.config.layers; ++layer) {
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
