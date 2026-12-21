// ninfer::ops - the residency map of a streamed sparse-attention layer (contract in
// include/ninfer/ops/kv_stream.h). One CTA of 1,024 threads resolves a call: it looks up every
// block the queries read, claims the missing ones, picks their slots with a clock sweep and
// re-points the table; a second launch of a fixed grid copies the claimed and rewritten blocks
// from the host copy (or the named prefix source for blocks the host copy does not hold) into
// their slots. Both read the call's position from a device word and the number of copies from
// the map, so a captured graph replays them at any position.
#include "ninfer/ops/kv_stream.h"

#include "core/device_launch.h"
#include "core/device_wait.h"
#include "core/paged_kv_storage.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kResolveThreads = 1024;
constexpr int kHostPage       = kPagedKVPageSize;
constexpr int kBlocksPerPage  = kHostPage / kKvStreamPageTokens; // 16
// Blocks one call writes: positions first .. first + 15 span at most five blocks.
constexpr int kWrittenBlocks = kKvStreamMaxTokens / kKvStreamPageTokens + 1;
// A slot's reference inside the resolve that is running: column 0 or a block the call wrote
// (the fallback keeps those), a draft column (droppable), or nothing.
constexpr int kRefNone = 0, kRefDraft = 1, kRefPrimary = 2;
constexpr int kCopyThreads   = 256;
constexpr int kCopyBlocks    = 64;

// control words: [0] epoch, [1] hand, [2] copies, [3] this round's overflow (0 clean, 1 a
// recoverable draft-column overflow, 2 column 0 cannot be kept complete), [4..9] u64 calls /
// lookups / copies, [10] distinct blocks needed, [11] blocks placed, [12] blocks the fallback
// must keep, [13] of those actually placed, [14..15] unused.
constexpr int kControlWords = 16;

static_assert(kHostPage % kKvStreamPageTokens == 0);

// One plane of the storage: its row bytes (one position, one head) and its host and pool bases.
struct Plane {
    const unsigned char* host = nullptr;
    unsigned char* pool       = nullptr;
    int words                 = 0; // 8-byte words of one block's rows of one head
    int row_bytes             = 0;
};

struct Planes {
    Plane plane[4];
    int count = 0;
    int heads = 0;
};

// Block-wide exclusive prefix sum of one int per thread; `total` is the sum over the block.
__device__ int block_scan(int value, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = value;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, offset);
        if (lane >= offset) x += y;
    }
    if (lane == 31) warp_sums[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int t = warp_sums[lane];
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, offset);
            if (lane >= offset) t += y;
        }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total            = warp_sums[31];
    const int before = x - value + (warp > 0 ? warp_sums[warp - 1] : 0);
    __syncthreads();
    return before;
}

__device__ __forceinline__ unsigned long long* counters(const KvStreamMap& m) {
    return reinterpret_cast<unsigned long long*>(m.control + 4);
}

__global__ void __launch_bounds__(kResolveThreads)
    resolve_kernel(KvStreamMap m, const int* __restrict__ first_word,
                   const int* __restrict__ selected, int* __restrict__ counts, int tokens,
                   int selected_stride, bool draft_columns) {
    __shared__ int s_misses, s_lookups, s_refreshes, s_cut, s_primary;
    __shared__ int s_listed, s_written; // compact copy-list indices, independent of s_misses
    __shared__ int s_evicted_draft;     // draft slots this call reclaimed for a primary block
    __shared__ int warp_sums[32];
    __shared__ int read_written[kWrittenBlocks];
    __shared__ int refresh_block[kWrittenBlocks], refresh_slot[kWrittenBlocks];
    const int first = *first_word;
    const int low   = first / kKvStreamPageTokens;
    const int high  = (first + tokens - 1) / kKvStreamPageTokens; // inclusive
    const int epoch = m.control[0] + 1;
    // s_misses counts every distinct miss, including those beyond the copy list. The list
    // itself stays compact: at most one entry per pool slot for column selections, then the
    // blocks this call wrote. Column 0 ran first, so its whole shortlist is always listed.
    const int capacity = m.slots + kWrittenBlocks;
    if (threadIdx.x == 0) {
        s_misses    = 0;
        s_lookups   = 0;
        s_refreshes = 0;
        s_primary   = 0;
        s_listed    = 0;
        s_written   = 0;
        s_evicted_draft = 0;
        // These words describe this resolve only. A round that overflowed degrades in place and
        // reads them back, so a previous round's value must not linger into the next one.
        m.control[3]  = 0;
        m.control[10] = 0; // distinct blocks this call needs
        m.control[11] = 0; // blocks the pool could place
        m.control[12] = 0; // blocks the fallback must keep
        m.control[13] = 0; // of those, the blocks the pool could place
        m.control[14] = 0; // hot-source misses (SSD tier), read by the host on error
    }
    if (threadIdx.x < kWrittenBlocks) read_written[threadIdx.x] = 0;
    __syncthreads();
    // Reference bits describe this resolve only: column 0 and the blocks the call wrote are what
    // the fallback keeps, a draft column's may be reclaimed. Clearing them here (instead of
    // letting the clock decay a bit two passes later) keeps a stale bit from pinning a slot and
    // makes "the pool may take this slot" answerable in one pass.
    for (int i = threadIdx.x; i < m.slots; i += kResolveThreads) { m.slot_ref[i] = kRefNone; }
    __syncthreads();

    // 1. Every block a query reads: a resident one takes this call's stamp and its reference
    //    bit, a missing one is claimed exactly once (-1 -> -2). The blocks this call wrote wait
    //    for step 2. A query's own incomplete block is always among them.
    //    1a runs column 0 alone: a block can appear in several columns' shortlists, and without
    //    the barrier a draft column could claim it first and it would never be marked as a block
    //    the fallback has to keep. 1b then handles the draft columns.
    int lookups = 0;
    {
        const int p      = first;
        const int count  = counts[0];
        const bool tail  = (p + 1) % kKvStreamPageTokens != 0;
        const int* list  = selected;
        const int blocks = count + (tail ? 1 : 0);
        for (int i = threadIdx.x; i < blocks; i += kResolveThreads) {
            const int b = i < count ? list[i] : p / kKvStreamPageTokens;
            if (b >= low && b <= high) {
                read_written[b - low] = 1;
                continue;
            }
            ++lookups;
            const int slot = m.table[b];
            if (slot >= 0) {
                m.slot_ref[slot]   = kRefPrimary;
            } else if (slot == -1 && atomicCAS(&m.table[b], -1, -2) == -1) {
                const int at = atomicAdd(&s_misses, 1);
                if (at < m.slots) {
                    const int pos       = atomicAdd(&s_listed, 1);
                    m.copy_block[pos]   = b;
                    m.copy_primary[pos] = 1;
                }
            }
        }
    }
    __syncthreads();
    for (int q = 1; q < tokens; ++q) {
        const int p      = first + q;
        const int count  = counts[q];
        const bool tail  = (p + 1) % kKvStreamPageTokens != 0;
        const int* list  = selected + static_cast<long long>(q) * selected_stride;
        const int blocks = count + (tail ? 1 : 0);
        for (int i = threadIdx.x; i < blocks; i += kResolveThreads) {
            const int b = i < count ? list[i] : p / kKvStreamPageTokens;
            if (b >= low && b <= high) {
                read_written[b - low] = 1;
                continue;
            }
            ++lookups;
            const int slot = m.table[b];
            if (slot >= 0) {
                // A draft column never downgrades a block column 0 already reads: the fallback
                // may take a draft's slot, never a primary one. A call without draft columns
                // reads only committed tokens, so every block it reads is primary.
                if (!draft_columns || m.slot_ref[slot] == kRefPrimary) {
                    m.slot_ref[slot] = kRefPrimary;
                } else {
                    m.slot_ref[slot] = kRefDraft;
                }
            } else if (slot == -1 && atomicCAS(&m.table[b], -1, -2) == -1) {
                const int at = atomicAdd(&s_misses, 1);
                if (at < m.slots) {
                    const int pos       = atomicAdd(&s_listed, 1);
                    m.copy_block[pos]   = b;
                    m.copy_primary[pos] = draft_columns ? 0 : 1;
                }
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);
    __syncthreads();

    // 2. The blocks this call wrote: one the call reads is copied again (into its slot when it
    //    has one), one it does not read leaves the pool, so no slot keeps bytes the host copy
    //    has replaced.
    if (threadIdx.x <= high - low) {
        const int b    = low + threadIdx.x;
        const int slot = m.table[b];
        if (read_written[threadIdx.x] != 0) {
            atomicAdd(&s_lookups, 1);
            if (slot >= 0) {
                m.slot_ref[slot]   = kRefPrimary;
                const int r        = atomicAdd(&s_refreshes, 1);
                refresh_block[r]   = b;
                refresh_slot[r]    = slot;
            } else {
                (void)atomicAdd(&s_misses, 1);
                m.table[b] = -2;
                // Written blocks are listed after the column selections in a compact tail, so
                // an overflowing union can never crowd them out of the copy list.
                const int w   = atomicAdd(&s_written, 1);
                const int pos = s_listed + w;
                if (pos < capacity) {
                    m.copy_block[pos]   = b;
                    // 2 marks a block this call wrote (not a selected history block): a verify
                    // call whose trailing columns clamp their position can leave the last block
                    // of [low, high] unwritten, and the hot-pool copy skips it instead of
                    // treating it as a missing prefetch.
                    m.copy_primary[pos] = 2;
                }
            }
        } else if (slot >= 0) {
            m.table[b]         = -1;
            m.slot_block[slot] = -1;
        }
    }
    __syncthreads();

    // 3. Primary first: column 0's blocks and the blocks this call wrote move to the front of the
    //    copy list, so the sweep below hands them slots before any draft column's block. The
    //    block, its slot and its class move together — the copy kernel pairs them by index, and a
    //    partial swap would point a block at another block's bytes. One thread does it: the kernel
    //    is single-CTA and the list is bounded by the pool size.
    const int need = s_misses, n = m.slots;
    const int listed = s_listed + s_written;
    if (threadIdx.x == 0) {
        int write = 0;
        for (int k = 0; k < listed; ++k) {
            if (m.copy_primary[k] == 0) { continue; }
            if (write != k) {
                const int block   = m.copy_block[write];
                const int slot    = m.copy_slot[write];
                const int primary = m.copy_primary[write];
                m.copy_block[write]   = m.copy_block[k];
                m.copy_slot[write]    = m.copy_slot[k];
                m.copy_primary[write] = m.copy_primary[k];
                m.copy_block[k]   = block;
                m.copy_slot[k]    = slot;
                m.copy_primary[k] = primary;
            }
            ++write;
        }
        s_primary = write;
    }
    __syncthreads();

    // 4. One slot per missing block: a clock sweep from the hand, a window of at most one slot
    //    per thread (a pool smaller than the CTA must not show a slot to two threads). A slot this
    //    sweep already handed out (stamped with this epoch) is never taken twice. Two passes: the
    //    first takes only slots nothing reads this round, so a pool that has filled with older
    //    blocks still serves a verification whose own union fits; the second may reclaim a draft
    //    column's slot, which costs that column its KV and is reported as a recoverable overflow.
    //    Column 0's blocks and the blocks the call wrote are in the first `s_primary` entries of
    //    the copy list and are never reclaimed.
    const int target = need < n ? need : n;
    const int window = n < kResolveThreads ? n : kResolveThreads;
    const bool sweeps = static_cast<int>(threadIdx.x) < window;
    int hand = m.control[1], got = 0;
    for (int pass = 0; pass < 2 && got < target; ++pass) {
        const bool reclaim_drafts = pass == 1;
        for (int scanned = 0; got < target && scanned < 3 * n; scanned += window) {
            const int j     = static_cast<int>((static_cast<long long>(hand) + threadIdx.x) % n);
            const bool mine = sweeps && m.slot_stamp[j] == epoch;
            const bool idle = m.slot_block[j] < 0 || m.slot_ref[j] == kRefNone;
            const bool taken = sweeps && !mine &&
                               (idle || (reclaim_drafts && m.slot_ref[j] == kRefDraft));
            int total        = 0;
            const int rank   = block_scan(taken ? 1 : 0, warp_sums, total);
            const int want   = target - got;
            if (threadIdx.x == 0) s_cut = window;
            __syncthreads();
            // The hand stops just past the last slot taken.
            if (taken && rank == want - 1) s_cut = threadIdx.x + 1;
            __syncthreads();
            const int cut = s_cut;
            if (taken && rank < want) {
                m.copy_slot[got + rank] = j;
                m.slot_stamp[j]         = epoch; // a sweep that wraps around must not take it twice
                if (m.slot_ref[j] == kRefDraft) { atomicAdd(&s_evicted_draft, 1); }
            }
            got += total < want ? total : want;
            hand = static_cast<int>((static_cast<long long>(hand) + cut) % n);
            __syncthreads();
        }
    }

    const int placed = got < need ? got : need;

    // 4. Re-point the table; the rewritten blocks join the copies in their own slots.
    for (int k = threadIdx.x; k < listed; k += kResolveThreads) {
        const int b = m.copy_block[k];
        if (k >= placed) {
            m.table[b] = -1; // a draft column's block the pool could not hold
            continue;
        }
        const int slot = m.copy_slot[k];
        const int old  = m.slot_block[slot];
        if (old >= 0) m.table[old] = -1;
        m.slot_block[slot] = b;
        m.slot_ref[slot]   = m.copy_primary[k] != 0 ? kRefPrimary : kRefDraft;
        m.table[b]         = slot;
    }
    if (placed < need) {
        // Blocks claimed beyond the copy list are still -2 in the table. Reset them so the
        // map and the attention's block table agree; only an overflowing round pays this scan.
        __syncthreads();
        for (int b = threadIdx.x; b < m.blocks; b += kResolveThreads) {
            if (m.table[b] == -2) { m.table[b] = -1; }
        }
        __syncthreads();
    }
    if (threadIdx.x < s_refreshes) {
        const int at = placed + threadIdx.x;
        m.copy_block[at]   = refresh_block[threadIdx.x];
        m.copy_slot[at]    = refresh_slot[threadIdx.x];
        // 3 marks a written block refreshed in place: it is a block of [low, high] the call
        // reads, so the hot-pool copy skips it if it is a clamped column's phantom block.
        m.copy_primary[at] = 3;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int copies = placed + s_refreshes;
        m.control[0]     = epoch;
        m.control[1]     = hand;
        m.control[2]     = copies;
        if (placed < need || s_evicted_draft > 0) {
            // Code 2 means the blocks this call must keep did not fit: column 0's shortlist (or,
            // for a call without draft columns, any committed column's) would be dirty, so no
            // in-place degradation is safe and the caller refuses the call instead of returning
            // hidden states computed from missing KV. Code 1 also covers a call that placed every
            // missing block by reclaiming a draft column's slot: that column's KV is gone, so its
            // drafts are withheld even though the pool looked roomy.
            const int code = draft_columns && s_primary <= placed ? 1 : 2;
            m.control[3]   = code;
            if (m.round_flags != nullptr) {
                atomicMax(m.round_flags + m.lane, code);
            }
            if (draft_columns && m.round_flags != nullptr) {
                // The dropped draft blocks are -1 in the table. sparse_softmax_attention indexes
                // the table without a bounds check, so empty the draft columns' shortlists: they
                // then read only their own incomplete block, which the call wrote and resolve
                // kept. The MTP acceptance path withholds their drafts entirely. A call whose
                // columns are committed tokens never takes this path: emptying one of them would
                // make a real prompt position attend to a single block.
                for (int q = 1; q < tokens; ++q) { counts[q] = 0; }
            }
        }
        m.control[10]    = need;
        m.control[11]    = placed;
        m.control[12]    = s_primary;
        m.control[13]    = placed < s_primary ? placed : s_primary;
        unsigned long long* c = counters(m);
        c[0] += 1ull;
        c[1] += static_cast<unsigned long long>(s_lookups);
        c[2] += static_cast<unsigned long long>(copies);
    }
}

// Copy k of the last resolve: block b's rows of every head and plane, from its host page into
// its slot, in 8-byte words. A block the host copy does not hold (the lane's prefix, streamed
// tier) sources its 64-position block record from the prefix table instead: one segment
// lookup per copy, each plane at its offset within the record.
__global__ void __launch_bounds__(kCopyThreads) copy_kernel(KvStreamMap m, Planes planes,
                                                           KvStreamPrefixSource prefix) {
    const int copies = m.control[2];
    int per_block    = 0;
    for (int a = 0; a < planes.count; ++a) per_block += planes.plane[a].words * planes.heads;
    for (int k = blockIdx.x; k < copies; k += gridDim.x) {
        const long long b    = m.copy_block[k];
        const long long slot = m.copy_slot[k];
        const long long page = b / kBlocksPerPage;
        const int within     = static_cast<int>(b % kBlocksPerPage) * kKvStreamPageTokens;
        const KvStreamPrefixSegment* prefix_segment = nullptr;
        for (int s = 0; s < prefix.segment_count; ++s) {
            const KvStreamPrefixSegment& segment = prefix.segments[s];
            if (page >= segment.first_block &&
                page < static_cast<long long>(segment.first_block + segment.count)) {
                prefix_segment = &segment;
                break;
            }
        }
        for (int i = threadIdx.x; i < per_block; i += blockDim.x) {
            int rest = i, a = 0;
            while (rest >= planes.plane[a].words * planes.heads) {
                rest -= planes.plane[a].words * planes.heads;
                ++a;
            }
            const Plane& plane = planes.plane[a];
            const int head     = rest / plane.words;
            const int word     = rest % plane.words;
            const unsigned char* host_base;
            long long source;
            if (prefix_segment != nullptr) {
                // The record's plane page is the host page's layout at its within-record offset.
                host_base = reinterpret_cast<const unsigned char*>(prefix_segment->base) +
                            (page - prefix_segment->first_block) * prefix.record_stride +
                            prefix.plane_offset[a];
                source = (head * kHostPage + within) * static_cast<long long>(plane.row_bytes);
            } else {
                host_base = plane.host;
                source =
                    ((page * planes.heads + head) * kHostPage + within) *
                    static_cast<long long>(plane.row_bytes);
            }
            const long long target =
                ((slot * planes.heads + head) * kKvStreamPageTokens) * plane.row_bytes;
            reinterpret_cast<uint2*>(plane.pool + target)[word] =
                reinterpret_cast<const uint2*>(host_base + source)[word];
        }
    }
}

// The SSD tier's copy: block b's per-slot plane bytes come from hot slot hot.table[b] in the
// pinned hot pool (which shares the pool's per-slot plane order) into the GPU pool slot.
struct HotPoolPlanes {
    unsigned char* base[4] = {nullptr, nullptr, nullptr, nullptr};
    int plane_bytes[4]     = {0, 0, 0, 0};
    int count              = 0;
};

__global__ void __launch_bounds__(kCopyThreads)
    copy_hot_kernel(KvStreamMap m, KvStreamHotSource hot, HotPoolPlanes pool) {
    const int copies = m.control[2];
    for (int k = blockIdx.x; k < copies; k += gridDim.x) {
        const long long b    = m.copy_block[k];
        const long long slot = m.copy_slot[k];
        const long long hs   = *reinterpret_cast<const volatile int*>(&hot.table[b]);
        if (hs < 0 || hs >= hot.slots) {
            if (hs < 0 && (m.copy_primary[k] == 2 || m.copy_primary[k] == 3)) {
                // A block this call's [low, high] claims it wrote but its clamped verify columns
                // never actually wrote (positions clamp at the extent); nothing reads it.
                continue;
            }
            // The prefetch did not load a selected block. Publish the error for the host's check
            // point and skip the copy.
            printf("[ssd] hot miss block %lld hs %lld\n", b, hs);
            atomicExch_system(m.control + 14, 1);
            continue;
        }
        const unsigned char* source = hot.base + static_cast<unsigned long long>(hs) * hot.record_bytes;
        for (int a = 0; a < pool.count; ++a) {
            const int bytes = pool.plane_bytes[a];
            const uint4* src =
                reinterpret_cast<const uint4*>(source + hot.plane_offset[a]);
            uint4* dst = reinterpret_cast<uint4*>(
                pool.base[a] + static_cast<unsigned long long>(slot) * bytes);
            for (int i = threadIdx.x; i < bytes / 16; i += blockDim.x) { dst[i] = src[i]; }
        }
    }
}

__global__ void reset_kernel(KvStreamMap m) {
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    const long long start  = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (long long i = start; i < m.blocks; i += stride) m.table[i] = -1;
    for (long long i = start; i < m.slots; i += stride) {
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i]   = kRefNone;
    }
    if (start < kControlWords) m.control[start] = 0;
}

__global__ void evict_kernel(KvStreamMap m, int first_block, int end_block) {
    for (int b = first_block + static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         b < end_block; b += static_cast<int>(gridDim.x * blockDim.x)) {
        const int slot = m.table[b];
        if (slot >= 0) {
            m.table[b]         = -1;
            m.slot_block[slot] = -1;
        }
    }
}

// An overflowed lane offers no drafts. Zeroing the extent before acceptance makes the acceptance
// kernel license column 0's target token with its own lengths/anchors/selected-hidden bookkeeping,
// instead of the host patching three egress words after the device has already moved on.
__global__ void degrade_extents_kernel(const std::int32_t* __restrict__ flags,
                                       const std::uint32_t* __restrict__ row_lanes,
                                       std::int32_t* __restrict__ extents, int rows) {
    const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row < rows && flags[row_lanes[row]] != 0) { extents[row] = 0; }
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("kv_stream: ") + message); }
}

std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// The planes of a storage that a block's copy moves, checked against the host copy's and the
// pool's tensors.
Planes planes_of(const KvStreamMap& map, const PagedKVLayerView& host,
                 const PagedKVLayerView& pool) {
    require(host.storage == pool.storage && host.head_dim == pool.head_dim &&
                host.num_kv_heads == pool.num_kv_heads && host.num_kv_heads > 0,
            "the host copy and the pool must share one storage and geometry");
    const PagedKVStorageLayout layout = paged_kv_storage_layout(host.storage, host.head_dim);
    const std::int32_t pages          = host.k_pages.ne[3];
    require(pages > 0 && static_cast<std::int64_t>(pages) * kBlocksPerPage >= map.blocks,
            "the host copy must hold every block of the map");
    Planes out;
    out.heads       = host.num_kv_heads;
    const auto plane = [&](const Tensor& h, const Tensor& p, std::int32_t leading, DType dtype) {
        require(h.data != nullptr && p.data != nullptr && h.dtype == dtype && p.dtype == dtype &&
                    h.is_contiguous() && p.is_contiguous() && h.ne[0] == leading &&
                    p.ne[0] == leading && h.ne[1] == kHostPage &&
                    p.ne[1] == kKvStreamPageTokens && h.ne[2] == out.heads &&
                    p.ne[2] == out.heads && h.ne[3] == pages && p.ne[3] == map.slots,
                "a plane does not match the storage, the host copy or the pool");
        const auto row_bytes = static_cast<int>(leading * static_cast<std::int32_t>(dtype_size(dtype)));
        require(row_bytes * kKvStreamPageTokens % 8 == 0, "a block's rows must be whole words");
        out.plane[out.count++] = Plane{static_cast<const unsigned char*>(h.data),
                                       static_cast<unsigned char*>(p.data),
                                       row_bytes * kKvStreamPageTokens / 8, row_bytes};
    };
    plane(host.k_pages, pool.k_pages, layout.key.data_leading_extent, layout.key.data_dtype);
    plane(host.v_pages, pool.v_pages, layout.value.data_leading_extent, layout.value.data_dtype);
    if (layout.key.has_scale()) {
        plane(host.k_scale_pages, pool.k_scale_pages, layout.key.scale_leading_extent,
              layout.key.scale_dtype);
    }
    if (layout.value.has_scale()) {
        plane(host.v_scale_pages, pool.v_scale_pages, layout.value.scale_leading_extent,
              layout.value.scale_dtype);
    }
    require(pool.block_table.data == map.table && pool.block_table.dtype == DType::I32 &&
                pool.block_table.ne[0] == map.blocks,
            "the pool's block table must be the map's table");
    return out;
}

} // namespace

std::size_t kv_stream_map_bytes(std::int32_t blocks, std::int32_t slots) {
    require(blocks > 0 && slots > 0, "a map needs blocks and slots");
    const auto words = [](std::int64_t n) { return aligned(std::size_t(n) * 4); };
    return words(blocks) + 3 * words(slots) + 3 * words(std::int64_t(slots) + kWrittenBlocks) +
           words(kControlWords);
}

KvStreamMap kv_stream_map(void* memory, std::int32_t blocks, std::int32_t slots) {
    require(memory != nullptr, "the map needs memory");
    auto* at       = static_cast<unsigned char*>(memory);
    const auto take = [&](std::int64_t n) {
        auto* p = reinterpret_cast<std::int32_t*>(at);
        at += aligned(std::size_t(n) * 4);
        return p;
    };
    KvStreamMap map;
    map.blocks     = blocks;
    map.slots      = slots;
    map.table      = take(blocks);
    map.slot_block = take(slots);
    map.slot_stamp = take(slots);
    map.slot_ref   = take(slots);
    map.copy_block   = take(std::int64_t(slots) + kWrittenBlocks);
    map.copy_slot    = take(std::int64_t(slots) + kWrittenBlocks);
    map.copy_primary = take(std::int64_t(slots) + kWrittenBlocks);
    map.control      = take(kControlWords);
    (void)kv_stream_map_bytes(blocks, slots);
    return map;
}

void kv_stream_reset(const KvStreamMap& map, cudaStream_t stream) {
    require(map.table != nullptr && map.blocks > 0 && map.slots > 0, "an empty map");
    const int grid = static_cast<int>(
        std::clamp<std::int64_t>((std::max(map.blocks, map.slots) + 255) / 256, 1, 1024));
    reset_kernel<<<grid, 256, 0, stream>>>(map);
    CUDA_CHECK(cudaGetLastError());
}

void kv_stream_resolve(const KvStreamMap& map, const Tensor& first_position,
                       const Tensor& selected, const Tensor& counts, const PagedKVLayerView& host,
                       const PagedKVLayerView& pool, const KvStreamPrefixSource& prefix,
                       bool draft_columns, cudaStream_t stream) {
    require(map.table != nullptr, "an empty map");
    require(selected.dtype == DType::I32 && selected.is_contiguous() && selected.data != nullptr &&
                selected.ne[0] >= 1 && selected.ne[0] <= kQsaTopBlocksMax && selected.ne[1] > 0,
            "selected must be contiguous I32 [top_blocks, tokens]");
    const std::int32_t tokens = selected.ne[1];
    const std::int32_t stride = selected.ne[0];
    require(tokens <= kKvStreamMaxTokens, "a resolved call has at most 16 queries");
    // A verify's columns can pick disjoint selections, but the pool only has to hold one column's
    // shortlist plus the blocks the call writes. On overflow resolve_kernel places those first and
    // drops the draft columns' blocks, so the round can accept column 0 alone. This per-call
    // check enforces that bound; control[3] reports the round's overflow to the caller.
    require(map.slots >= kv_stream_single_column_slots(stride, tokens),
            "the pool cannot hold the blocks of one call");
    require(counts.dtype == DType::I32 && counts.is_contiguous() && counts.data != nullptr &&
                counts.ne[0] == tokens,
            "counts must be contiguous I32 [tokens]");
    require(first_position.dtype == DType::I32 && first_position.data != nullptr,
            "first_position must be a device I32 word");
    const Planes planes = planes_of(map, host, pool);
    resolve_kernel<<<1, kResolveThreads, 0, stream>>>(
        map, static_cast<const int*>(first_position.data), static_cast<const int*>(selected.data),
        static_cast<int*>(counts.data), tokens, stride, draft_columns);
    CUDA_CHECK(cudaGetLastError());
    copy_kernel<<<kCopyBlocks, kCopyThreads, 0, stream>>>(map, planes, prefix);
    CUDA_CHECK(cudaGetLastError());
}

void kv_stream_reserve_hot(const KvStreamMap& map, const Tensor& first_position,
                           const Tensor& selected, const Tensor& counts, bool draft_columns,
                           cudaStream_t stream) {
    require(map.table != nullptr, "an empty map");
    require(selected.dtype == DType::I32 && selected.is_contiguous() && selected.data != nullptr &&
                selected.ne[0] >= 1 && selected.ne[0] <= kQsaTopBlocksMax && selected.ne[1] > 0,
            "selected must be contiguous I32 [top_blocks, tokens]");
    const std::int32_t tokens = selected.ne[1];
    const std::int32_t stride = selected.ne[0];
    require(tokens <= kKvStreamMaxTokens, "a resolved call has at most 16 queries");
    require(map.slots >= kv_stream_single_column_slots(stride, tokens),
            "the pool cannot hold the blocks of one call");
    require(counts.dtype == DType::I32 && counts.is_contiguous() && counts.data != nullptr &&
                counts.ne[0] == tokens,
            "counts must be contiguous I32 [tokens]");
    require(first_position.dtype == DType::I32 && first_position.data != nullptr,
            "first_position must be a device I32 word");
    resolve_kernel<<<1, kResolveThreads, 0, stream>>>(
        map, static_cast<const int*>(first_position.data), static_cast<const int*>(selected.data),
        static_cast<int*>(counts.data), tokens, stride, draft_columns);
    CUDA_CHECK(cudaGetLastError());
}

void kv_stream_copy_hot(const KvStreamMap& map, const KvStreamHotSource& hot,
                        const PagedKVLayerView& pool, cudaStream_t stream) {
    require(hot.base != nullptr && hot.table != nullptr && hot.record_bytes % 16 == 0 &&
                hot.plane_count > 0 && hot.plane_count <= 4 && hot.slots > 0,
            "the hot source is incomplete");
    const PagedKVStorageLayout layout = paged_kv_storage_layout(pool.storage, pool.head_dim);
    require(pool.num_kv_heads > 0 && pool.block_table.data == map.table &&
                pool.block_table.dtype == DType::I32 && pool.block_table.ne[0] == map.blocks,
            "the pool's block table must be the map's table");
    HotPoolPlanes out;
    out.count = 0;
    const auto plane = [&](const Tensor& p, std::int32_t leading, DType dtype) {
        const std::int32_t row_bytes = leading * static_cast<std::int32_t>(dtype_size(dtype));
        const std::int32_t bytes     = row_bytes * kKvStreamPageTokens * pool.num_kv_heads;
        require(p.data != nullptr && p.dtype == dtype && p.is_contiguous() && p.ne[0] == leading &&
                    p.ne[1] == kKvStreamPageTokens && p.ne[2] == pool.num_kv_heads &&
                    p.ne[3] == map.slots,
                "a pool plane does not match the storage or the pool");
        require(bytes % 16 == 0, "a hot plane block must be whole 16-byte words");
        require(out.count < hot.plane_count && hot.plane_bytes[out.count] == bytes &&
                    hot.plane_offset[out.count] % 16 == 0 &&
                    hot.plane_offset[out.count] + static_cast<std::uint64_t>(bytes) <=
                        hot.record_bytes,
                "the hot source does not match the pool's planes");
        out.base[out.count]        = static_cast<unsigned char*>(p.data);
        out.plane_bytes[out.count] = bytes;
        ++out.count;
    };
    plane(pool.k_pages, layout.key.data_leading_extent, layout.key.data_dtype);
    plane(pool.v_pages, layout.value.data_leading_extent, layout.value.data_dtype);
    if (layout.key.has_scale()) {
        plane(pool.k_scale_pages, layout.key.scale_leading_extent, layout.key.scale_dtype);
    }
    if (layout.value.has_scale()) {
        plane(pool.v_scale_pages, layout.value.scale_leading_extent, layout.value.scale_dtype);
    }
    require(out.count == hot.plane_count, "the hot source plane count does not match the pool");
    copy_hot_kernel<<<kCopyBlocks, kCopyThreads, 0, stream>>>(map, hot, out);
    CUDA_CHECK(cudaGetLastError());
}

void kv_stream_resolve_hot(const KvStreamMap& map, const Tensor& first_position,
                           const Tensor& selected, const Tensor& counts,
                           const KvStreamHotSource& hot, const PagedKVLayerView& pool,
                           bool draft_columns, cudaStream_t stream) {
    kv_stream_reserve_hot(map, first_position, selected, counts, draft_columns, stream);
    kv_stream_copy_hot(map, hot, pool, stream);
}

void kv_stream_evict(const KvStreamMap& map, std::int32_t first_block, std::int32_t end_block,
                     cudaStream_t stream) {
    require(map.table != nullptr, "an empty map");
    first_block = std::max(first_block, 0);
    end_block   = std::min(end_block, map.blocks);
    if (first_block >= end_block) { return; }
    const int grid = std::clamp((end_block - first_block + 255) / 256, 1, 1024);
    evict_kernel<<<grid, 256, 0, stream>>>(map, first_block, end_block);
    CUDA_CHECK(cudaGetLastError());
}

void kv_stream_degrade_verify_extents(const std::int32_t* round_flags,
                                      const std::uint32_t* row_lanes,
                                      std::int32_t* current_extents, std::int32_t rows,
                                      cudaStream_t stream) {
    require(round_flags != nullptr && row_lanes != nullptr && current_extents != nullptr &&
                rows > 0,
            "the round fallback needs flags, row lanes and extents");
    const int grid = (rows + 255) / 256;
    degrade_extents_kernel<<<grid, 256, 0, stream>>>(round_flags, row_lanes, current_extents,
                                                     rows);
    CUDA_CHECK(cudaGetLastError());
}

KvStreamCounters kv_stream_counters(const KvStreamMap& map, cudaStream_t stream) {
    require(map.control != nullptr, "an empty map");
    std::array<std::int32_t, kControlWords> control{};
    CUDA_CHECK(cudaMemcpyAsync(control.data(), map.control, sizeof(control),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(ninfer::wait_for_stream(stream));
    const auto u64 = [&](int at) {
        return static_cast<std::uint64_t>(static_cast<std::uint32_t>(control[at])) |
               static_cast<std::uint64_t>(static_cast<std::uint32_t>(control[at + 1])) << 32;
    };
    return {.calls = u64(4), .lookups = u64(6), .copies = u64(8), .overflow = control[3] != 0};
}

} // namespace ninfer::ops
