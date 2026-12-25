#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

// NVSHMEM transfers to peers whose memory is not mapped into this GPU (another node). Built only with NVSHMEM.
namespace dsdecompx::cuda {

struct RemotePut {
    void* destination = nullptr;          // symmetric address of the receive buffer
    const void* source = nullptr;
    std::size_t bytes = 0;
    std::uint64_t* signal = nullptr;      // symmetric address of the receiver's signal
    std::uint64_t value = 0;
    int pe = -1;
};

// One kernel per 32 peers: every thread starts the non-blocking put of one peer, one thread waits for all of them
// (quiet), and every thread then sets its peer's signal. The puts of all peers are in flight together, and the stream
// carries one launch instead of a put, a signal and a wait per peer.
void launch_remote_puts(const RemotePut* puts, std::size_t count, cudaStream_t stream);

} // namespace dsdecompx::cuda
