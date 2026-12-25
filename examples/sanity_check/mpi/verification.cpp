// Verification of the CPU path against references that do not use dsDecompX; see ../verification/verification.hpp.
//
//   mpirun -n <ranks> dsdecompx_mpi_verification [particles] [epochs] [periodic 0|1]
#include "../verification/verification.hpp"

#include <cstdlib>

namespace {
void* allocate(std::size_t bytes) { return std::malloc(bytes); }
void release(void* pointer) { std::free(pointer); }
}

int main(int argc, char** argv) {
    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    verification::Memory memory;
    memory.allocate = allocate;
    memory.release = release;
    const int status = verification::run(memory, argc, argv, 1);
    MPI_Finalize();
    return status;
}
