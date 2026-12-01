#include "peer_copy.hpp"
#include "cuda_error.hpp"

#include <algorithm>

namespace dsdecompx::cuda {
namespace {

constexpr int kBatch = 32;
constexpr int kThreads = 256;

struct CopyBatch {
    int count;
    const unsigned char* source[kBatch];
    unsigned char* destination[kBatch];
    std::size_t bytes[kBatch];
};

struct SignalBatch {
    int count;
    std::uint64_t* address[kBatch];
    std::uint64_t value[kBatch];
};

// blockIdx.y picks the segment, blockIdx.x and threadIdx.x stride over it. 16-byte words when the segment allows it.
__global__ void copy_segments_kernel(CopyBatch batch) {
    const int s = blockIdx.y;
    if (s >= batch.count) return;
    const unsigned char* source = batch.source[s];
    unsigned char* destination = batch.destination[s];
    const std::size_t bytes = batch.bytes[s];
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const std::size_t first = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uintptr_t alignment = reinterpret_cast<std::uintptr_t>(source) |
                                     reinterpret_cast<std::uintptr_t>(destination) | bytes;
    if ((alignment & 15u) == 0) {
        const uint4* from = reinterpret_cast<const uint4*>(source);
        uint4* to = reinterpret_cast<uint4*>(destination);
        for (std::size_t i = first; i < bytes / 16; i += stride) to[i] = from[i];
    } else if ((alignment & 7u) == 0) {
        const unsigned long long* from = reinterpret_cast<const unsigned long long*>(source);
        unsigned long long* to = reinterpret_cast<unsigned long long*>(destination);
        for (std::size_t i = first; i < bytes / 8; i += stride) to[i] = from[i];
    } else {
        for (std::size_t i = first; i < bytes; i += stride) destination[i] = source[i];
    }
    // Peer writes become visible before any later signal from this GPU. One fence per block after the barrier (fences
    // are cumulative); a fence in every thread made large copies about 20 times slower.
    __syncthreads();
    if (threadIdx.x == 0) __threadfence_system();
}

__global__ void store_signals_kernel(SignalBatch batch) {
    const int t = threadIdx.x;
    if (t >= batch.count) return;
    __threadfence_system();
    *reinterpret_cast<volatile std::uint64_t*>(batch.address[t]) = batch.value[t];
}

__global__ void wait_signals_kernel(SignalBatch batch) {
    const int t = threadIdx.x;
    if (t < batch.count) {
        const volatile std::uint64_t* flag = batch.address[t];
        while (*flag < batch.value[t]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(64);
#endif
        }
    }
    // The data written before the signals is read by the kernels that follow on the stream.
    __threadfence_system();
}

SignalBatch make_batch(const SignalStore* signals, std::size_t count) {
    SignalBatch batch{};
    batch.count = static_cast<int>(count);
    for (std::size_t k = 0; k < count; ++k) {
        batch.address[k] = signals[k].address;
        batch.value[k] = signals[k].value;
    }
    return batch;
}

} // namespace

void launch_copy_segments(const CopySegment* segments, std::size_t count, cudaStream_t stream) {
    for (std::size_t first = 0; first < count; first += kBatch) {
        CopyBatch batch{};
        std::size_t largest = 0;
        for (std::size_t k = first; k < std::min(count, first + kBatch); ++k) {
            if (!segments[k].bytes) continue;
            const int s = batch.count++;
            batch.source[s] = static_cast<const unsigned char*>(segments[k].source);
            batch.destination[s] = static_cast<unsigned char*>(segments[k].destination);
            batch.bytes[s] = segments[k].bytes;
            largest = std::max(largest, segments[k].bytes);
        }
        if (!batch.count) continue;
        // At most 64 blocks per segment: each thread then copies several words (32 segments x 64 blocks fill the GPU).
        const std::size_t words = (largest + 15) / 16;
        const unsigned blocks = static_cast<unsigned>(
            std::min<std::size_t>(64, std::max<std::size_t>(1, (words + kThreads - 1) / kThreads)));
        copy_segments_kernel<<<dim3(blocks, static_cast<unsigned>(batch.count)), kThreads, 0, stream>>>(batch);
        detail::check(cudaGetLastError(), "launch batched segment copy kernel");
    }
}

void launch_store_signals(const SignalStore* signals, std::size_t count, cudaStream_t stream) {
    for (std::size_t first = 0; first < count; first += kBatch) {
        const std::size_t n = std::min<std::size_t>(kBatch, count - first);
        store_signals_kernel<<<1, kBatch, 0, stream>>>(make_batch(signals + first, n));
        detail::check(cudaGetLastError(), "launch signal store kernel");
    }
}

void launch_wait_signals(const SignalStore* signals, std::size_t count, cudaStream_t stream) {
    for (std::size_t first = 0; first < count; first += kBatch) {
        const std::size_t n = std::min<std::size_t>(kBatch, count - first);
        wait_signals_kernel<<<1, kBatch, 0, stream>>>(make_batch(signals + first, n));
        detail::check(cudaGetLastError(), "launch signal wait kernel");
    }
}

} // namespace dsdecompx::cuda
