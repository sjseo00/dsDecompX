// Verification of the CUDA path with the chosen transport against references that do not use dsDecompX; see
// ../verification/verification.hpp. The particle arrays are in managed memory, so the checks read them on the host.
//
//   mpirun -n <ranks> dsdecompx_cuda_verification <mpi|nccl|nvshmem> [particles] [epochs] [periodic 0|1]
#include "../verification/verification.hpp"

#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstdlib>

namespace {
void cuda_check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
    MPI_Abort(MPI_COMM_WORLD, 1);
}

void* allocate(std::size_t bytes) {
    void* pointer = nullptr;
    cuda_check(cudaMallocManaged(&pointer, bytes));
    return pointer;
}

void release(void* pointer) { cuda_check(cudaFree(pointer)); }

void synchronize(dsdecompx::ExecutionStream stream) {
    cuda_check(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
}

// Created after the Decomp, when the library has selected the GPU of this rank.
dsdecompx::ExecutionStream create_stream() {
    cudaStream_t stream{};
    cuda_check(cudaStreamCreate(&stream));
    return stream;
}

void destroy_stream(dsdecompx::ExecutionStream stream) {
    cuda_check(cudaStreamDestroy(static_cast<cudaStream_t>(stream)));
}
}

int main(int argc, char** argv) {
    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    verification::Memory memory;
    memory.name = "cuda";
    memory.execution = dsdecompx::ExecutionMode::Cuda;
    memory.space = dsdecompx::MemorySpace::CudaManaged;
    memory.backend = dsdecompx::parse_backend_selection(argc > 1 ? argv[1] : "mpi");
    memory.allocate = allocate;
    memory.release = release;
    memory.synchronize = synchronize;
    const int status = verification::run(memory, argc, argv, 2, create_stream, destroy_stream);

    MPI_Finalize();
    return status;
}
