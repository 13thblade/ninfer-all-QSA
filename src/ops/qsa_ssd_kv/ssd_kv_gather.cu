// Gather SSD/hot-pool block records directly into a paged device prefill layer.
#include "ssd_kv_internal.h"

#include "core/device_launch.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::qsa_ssd_detail {
namespace {

__global__ void __launch_bounds__(256)
    gather_bf16_kernel(const unsigned char* const* __restrict__ sources, int first_block,
                       int blocks,
                       QsaSsdRecordLayout layout, unsigned char* __restrict__ k,
                       unsigned char* __restrict__ v) {
    __shared__ const unsigned char* source;
    if (threadIdx.x == 0) { source = sources[blockIdx.x]; }
    __syncthreads();
    constexpr int kBlocksPerPage = kPagedKVPageSize / kQsaSsdBlockTokens;
    const int b = first_block + blockIdx.x;
    const int page = b / kBlocksPerPage;
    const int within = (b % kBlocksPerPage) * kQsaSsdBlockTokens;
    const int heads = static_cast<int>(layout.heads);
    const int row_bytes = static_cast<int>(layout.row_bytes[0]);
    const int vectors = heads * kQsaSsdBlockTokens * 32;
    for (int idx = threadIdx.x; idx < vectors; idx += blockDim.x) {
        const int vec = idx & 31;
        const int tmp = idx >> 5;
        const int t = tmp & 3;
        const int h = tmp >> 2;
        const int d = vec * 8;
        const std::uint64_t src =
            (static_cast<std::uint64_t>(h * kQsaSsdBlockTokens + t) * row_bytes) +
            static_cast<std::uint64_t>(d) * 2;
        const std::uint64_t dst =
            ((static_cast<std::uint64_t>(page) * heads + h) * kPagedKVPageSize + within + t) *
                row_bytes +
            static_cast<std::uint64_t>(d) * 2;
        *reinterpret_cast<int4*>(k + dst) =
            *reinterpret_cast<const int4*>(source + layout.plane_offset[0] + src);
        *reinterpret_cast<int4*>(v + dst) =
            *reinterpret_cast<const int4*>(source + layout.plane_offset[1] + src);
    }
}

} // namespace

void launch_gather_bf16(const unsigned char* const* sources, int first_block, int blocks,
                        QsaSsdRecordLayout layout,
                        void* k, void* v, cudaStream_t stream) {
    if (blocks == 0) { return; }
    gather_bf16_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const unsigned char* const*>(sources), first_block, blocks, layout,
        static_cast<unsigned char*>(k), static_cast<unsigned char*>(v));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::qsa_ssd_detail
