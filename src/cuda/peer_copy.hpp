#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

// Batched device copies and GPU-side flags used by the NCCL and NVSHMEM backends.
// Every function launches a few kernels on `stream` and never waits on the host.
namespace dsdecompx::cuda {

struct CopySegment {
    const void* source = nullptr;
    void* destination = nullptr;   // may be the memory of a peer GPU mapped into this GPU (NVLink or PCIe P2P)
    std::size_t bytes = 0;
};

// Copies every segment, 32 segments per kernel launch.
void launch_copy_segments(const CopySegment* segments, std::size_t count, cudaStream_t stream);

struct SignalStore {
    std::uint64_t* address = nullptr;  // may be peer GPU memory
    std::uint64_t value = 0;
};

// After a system-wide fence, writes each value to its address. Run it after the copies it announces.
void launch_store_signals(const SignalStore* signals, std::size_t count, cudaStream_t stream);

// The stream waits on the GPU until every address holds at least its value.
void launch_wait_signals(const SignalStore* signals, std::size_t count, cudaStream_t stream);

} // namespace dsdecompx::cuda
