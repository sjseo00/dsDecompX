# Sanity check of your installation

Run these programs after you install dsDecompX to confirm that your build works with your MPI (and your GPUs, for a CUDA build). They are built and registered with CTest by [`../CMakeLists.txt`](../CMakeLists.txt), so build the examples as described in [`../README.md`](../README.md) and run:

```sh
ctest --test-dir build --output-on-failure
```

All tests should pass. A failed test means that the installation, the MPI library, or the compiler setup has a problem; the output of `--output-on-failure` shows which operation failed.

The programs use `assert`. The build keeps assertions switched on in every build type, so a Release build checks as much as a Debug build.

## CPU

| CTest name | File | What it confirms |
|---|---|---|
| `dsdecompx.grid.unit` | `unit/grid_planner.cpp` | The process grid chosen for a given number of ranks (`Balanced`, and the fallback of `TopologyAware` when the node layout is unknown) |
| `dsdecompx.backend-selection.unit` | `unit/backend_selection.cpp` | The names that `parse_backend_selection` accepts (`auto`, `mpi`, `nccl`, `nvshmem`, in any letter case) and that other names are rejected |
| `dsdecompx.mpi.1`, `.2`, `.4` | `mpi/regression.cpp` | Migration, halo exchange (rebuild and reuse), registered fields of several types and widths, and `reverse_exchange` with `ReduceOp::Sum`, on 1, 2, and 4 MPI ranks |
| `dsdecompx.verification.mpi.<ranks>.periodic<0 or 1>` | `mpi/verification.cpp` | Migration, halo exchange, `reverse_exchange`, `reverse_halo`, and halo refresh against references that do not use dsDecompX, on 1, 2, 4, and 8 MPI ranks, with periodic and with reflecting boundaries; see [Verification](#verification) |

The small examples in `..` are also registered with CTest (`dsdecompx.example.<name>.<ranks>`); they must run without an error on 1, 2, and 4 ranks.

## CUDA

The programs in [`cuda/`](cuda/) confirm that the GPU path works with two ranks and are described in [`cuda/README.md`](cuda/README.md). They are off by default. dsDecompX must be built with CUDA, and you configure the examples with

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=<dsDecompX install> -DENABLE_CUDA=ON -DRUN_GPU_TESTS=ON
```

Add `-DENABLE_NCCL=ON` or `-DENABLE_NVSHMEM=ON` to check these transports as well (the installed dsDecompX must include them).

## Verification

`mpi/verification.cpp` and `cuda/verification.cu` share [`verification/verification.hpp`](verification/verification.hpp). Every particle is a function of its global id, so each rank computes the whole particle set by itself and compares it with what dsDecompX delivered. The program runs two phases: a uniform distribution on the uniform grid, and a clustered distribution with the subdomain boundaries moved by `rebalance` in every round (with the particle count as the load in even rounds and an application load, `RebalanceOptions::local_work`, in odd rounds). In each round the particles are placed anywhere in the box, so they cross several subdomains at once, and with periodic boundaries some of them start one or two box lengths outside the box.

| Check | Reference |
|---|---|
| Migration | Every id is owned by exactly one rank, by the rank whose subdomain holds it, with unchanged data |
| Halo exchange | The ghosts of a rank are exactly the particle images inside the halo band around its subdomain |
| `reverse_exchange` | A registered field summed back from the ghosts equals the sum over the reference images of all ranks |
| `reverse_halo` | A pair force computed once per pair equals the force from a loop over all particles with the minimum image |
| Halo refresh | A refresh on the existing plan keeps the ghost order and ids, and the ghosts follow their owners |
| Halo width check | A halo wider than the narrowest subdomain is refused by the `Decomp` constructor and by `set_halo_width()`; a halo exactly as wide is accepted |

Each phase prints one line that starts with `VERIFY` and ends with `result=PASSED` or `result=FAILED`; the counters in between must be zero except `migrated`, `ghosts`, and `boundary_moves`. To run it by hand with other sizes:

```sh
mpirun -n 27 ./sanity_check/dsdecompx_mpi_verification 8000 4 1          # particles, rounds, periodic (0 or 1)
mpirun -n 8 ./sanity_check/dsdecompx_cuda_verification nccl 8000 4 1     # transport first
```

The box edge is 20 and the halo width is 2.5, so the program is meant for process grids with at most seven subdomains per axis.
