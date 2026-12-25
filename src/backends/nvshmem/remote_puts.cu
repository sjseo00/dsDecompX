#include "backends/nvshmem/remote_puts.hpp"
#include "cuda/cuda_error.hpp"

#include <nvshmem.h>
#include <nvshmemx.h>

#include <algorithm>

namespace dsdecompx::cuda {
namespace {

constexpr int kBatch = 32;

struct RemoteBatch {
    int count;
    void* destination[kBatch];
    const void* source[kBatch];
    std::size_t bytes[kBatch];
    std::uint64_t* signal[kBatch];
    std::uint64_t value[kBatch];
    int pe[kBatch];
};

__global__ void remote_puts_kernel(RemoteBatch batch) {
    const int t = threadIdx.x;
    if (t < batch.count) nvshmem_putmem_nbi(batch.destination[t], batch.source[t], batch.bytes[t], batch.pe[t]);
    __syncthreads();
    // quiet completes every put of this PE, so a signal below is seen only after its payload has arrived.
    // A put with signal (putmem_signal_nbi) gave wrong ghosts on Hangang (libfabric/CXI).
    if (t == 0) nvshmem_quiet();
    __syncthreads();
    if (t < batch.count) nvshmemx_signal_op(batch.signal[t], batch.value[t], NVSHMEM_SIGNAL_SET, batch.pe[t]);
}

} // namespace

void launch_remote_puts(const RemotePut* puts, std::size_t count, cudaStream_t stream) {
    for (std::size_t first = 0; first < count; first += kBatch) {
        RemoteBatch batch{};
        for (std::size_t k = first; k < std::min(count, first + kBatch); ++k) {
            const int s = batch.count++;
            batch.destination[s] = puts[k].destination;
            batch.source[s] = puts[k].source;
            batch.bytes[s] = puts[k].bytes;
            batch.signal[s] = puts[k].signal;
            batch.value[s] = puts[k].value;
            batch.pe[s] = puts[k].pe;
        }
        remote_puts_kernel<<<1, kBatch, 0, stream>>>(batch);
        detail::check(cudaGetLastError(), "launch NVSHMEM remote put kernel");
    }
}

} // namespace dsdecompx::cuda
