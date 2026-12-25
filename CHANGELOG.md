# Changelog

## 1.0.0

- NVSHMEM backend: one kernel (`src/backends/nvshmem/remote_puts.cu`, NVSHMEM device API) serves all peers on another
  node: each thread starts the non-blocking put of one peer, one `nvshmem_quiet` completes them, and each thread then
  sets its peer's signal. The waits for incoming signals, remote or mapped, are one polling kernel on this GPU's memory.
  Before, every put, signal and wait was a separate stream operation that went through the CPU proxy one after another
  (three per remote peer, up to 26 peers).
- NVSHMEM backend: puts to another node land on 4 KiB boundaries. Symmetric buffers come from `nvshmem_align(4096)` and
  receive slots hold a multiple of 512 records. On Hangang (libfabric/CXI) a put to a destination that was not 64-byte
  aligned ran at 2.7 instead of 36 GB/s (8 MiB); the source alignment does not matter.
- `examples/communication_test`: settings `walk`, `work`, `balance`, `balance_every`, `threshold`, `relaxation`,
  `print_every`, `snapshot_stride` for the load-balancing test (particles gather toward one corner, boundaries moved by
  particle count or measured compute time every N steps); with these, the grid policy is `Balanced` for fixed and dynamic
  runs alike.
- `examples/load_balancing`: `snapshot_stride=N` writes every N-th particle with its owner rank at the first and the
  last step; CUTS lines give the subdomain boundaries; STEP lines also give fewest/most particles and fastest/slowest
  compute time of a rank.
- The halo width is now checked against the narrowest subdomain along every axis divided among two or more ranks. The
  `Decomp` constructor, `set_halo_width()`, a boundary move (`rebalance()`, `GridPolicy::Dynamic`) and
  `update_domain()`/`rescale_domain()` throw `std::invalid_argument` when the halo is wider; before, the ghosts beyond
  the adjacent subdomains were silently missing.
- Added the verification programs `examples/sanity_check/{mpi,cuda}/verification` (references computed without
  dsDecompX; see `examples/sanity_check/README.md`).
- `backend_smoke.cu` (sanity check) used the private `ParticleInfo::add_field_view()` and did not compile; it
  uses `add_field()` now.
- The Cabana versions of the MD, DEM, and SPH applications link `Cabana::Core` (the target exported by Cabana).
- Added `Config::advanced.reuse_buffers` (default `true`). With `false` every request for a GPU communication buffer
  allocates new device memory; it only serves to measure what the buffer reuse saves.
- `examples/load_balancing` selects the GPU before `MPI_Init` (a GPU-aware Cray MPICH switched off the GPU-to-GPU IPC
  transfers inside a node). New settings `cluster_cost` and `dynamic=2` (rebalance on the measured compute time).
- MD application: settings `positions_only`, `halo_plan`, `reuse_buffers` (dsDecompX) and `layout` (Cabana) for
  the ablation runs; the result line reports `pairs_per_owned` and `gpu_memory_mb`.
- MD, DEM and SPH applications: setting `sort=1` in all three backends puts the owned particles in cell order after each
  migration; its time is reported separately as `sort_ms`, so `migrate_ms` holds only the migration.
- NVSHMEM backend: the puts to peers on another node are non-blocking (`nvshmemx_putmem_nbi_on_stream`), so they are in
  flight together before the one `quiet` and the signals. The blocking puts went one at a time through the CPU proxy
  (about 16 us each on Hangang/Slingshot). A put with signal (`putmem_signal_nbi`) gave wrong ghosts there.
- MD application (dsDecompX, GPU): setting `overlap=1` computes the forces of the owned particles without ghost neighbors
  while the halo is refreshed on a second stream, and the other forces after it.
- `examples/load_balancing`: `pattern=1` starts the particles uniformly distributed and moves them all toward one side
  (`drift`); the result line reports the rank grid.

- Added `Decomp::rescale_domain()` (and `Decomposition::rescale_domain()`): the box change of `update_domain()` without
  dropping the halo plan. Between plan rebuilds the ghosts of a periodic face are then placed with the image shift of the
  current box; after `update_domain()` + a reused plan they kept the shift of the box of the last plan build, which put
  them off by the box change since then (NPT on several ranks). Defined as `DSDECOMPX_RESCALE_DOMAIN`.
- A host-memory halo exchange on a reused plan (`exchange_halo(particles, {rebuild = false})`) now refreshes the ghosts' velocities
  together with their positions; it used to leave them at the values of the last plan build. Defined as
  `DSDECOMPX_HOST_HALO_REFRESHES_VELOCITY` in `dsdecompx.hpp` (DeepScaleMD's CPU constraint solver needs it).

- Added `Decomp::forward_exchange()` (CUDA memory; MPI, NCCL and NVSHMEM backends): copies application fields registered with
  `add_field()` from the owned particles into the ghost slots that hold their copies, along the halo plan of the last device halo
  exchange. It is the adjoint of `reverse_exchange()` with `ReduceOp::Sum`, for differentiable per-layer exchange of node features
  (message-passing MLIP models). New test `dsdecompx.cuda.forward-exchange.<backend>`; the NVSHMEM path has not been run yet.
- The MPI backend now asks Open MPI whether it is CUDA-aware (`MPIX_Query_cuda_support()`
  from `<mpi-ext.h>`, when the header exists at build time). The earlier
  `MPIX_CUDA_AWARE_SUPPORT` check never fired because the header was not included, so only
  the `CUDA_AWARE_MPI` / `OMPI_MCA_opal_cuda_support` environment variables could turn the
  detection on. Added `Decomp::mpi_takes_device_pointers()` (MPI backend in use and the MPI
  library takes device pointers).
- Added split-phase halo exchange (`Decomp::begin_halo_exchange()` /
  `end_halo_exchange()`) so applications can overlap the exchange with work on
  owned particles, plus `Decomp::can_refresh_halo()` and
  `HaloResult::plan_reused`. `exchange_halo()` is unchanged: it is begin
  followed by end.
- CUDA halo exchange now reuses its plan between rebuilds. A call with
  `rebuild = false` re-reads the owner of every ghost slot instead of
  reclassifying all owned particles, so ghost membership and order stay fixed
  until the next rebuild (neighbor lists index ghost slots), and each such call
  skips the count readback, the count exchange and the field-schema collective
  (which is now one reduction instead of two). `HaloResult::layout_changed` is also set when a new plan was
  built. All ranks must pass the same `rebuild` value on device views.
- Added `GridPolicy::Dynamic`, nonuniform Cartesian axis cut planes, automatic
  owned-particle load balancing during migration, and the collective
  `Decomp::rebalance()` API for user-provided workload metrics.
- Added matching host and CUDA owner classification for dynamic domains and
  exposed current cut positions through `Topology::axis_cuts()`.

## 0.3.0

- Added host-side application-defined scalar/vector fields that participate in
  halo exchange and migration, plus generic reverse reductions (`Sum`, `Min`,
  `Max`, and `Replace`).
- Kept `reverse_halo()` as an MD compatibility API backed by generic reverse
  reduction on the host path.
- Added backend-neutral `Decomp`, `HaloPlan`, `MigrationPlan`, and split-phase
  halo APIs.
- Added persistent CUDA packing, unpacking, migration layout, and memory reuse.
- Added CUDA-aware MPI device transfers and explicit pinned-staging fallback.
- Added sparse NCCL send/receive and NVSHMEM one-sided symmetric-buffer paths.
- Added deterministic runtime backend selection and install-time dependency
  discovery for optional GPU backends.
- Corrected periodic self-neighbor matching on process-grid axes of length one:
  incoming direction slots now consume the opposite outgoing slot consistently
  across MPI, NCCL, and NVSHMEM.

## 0.2.0

- Added a standalone MPI-backed Cartesian decomposition library target.
- Added 26-neighbor halo exchange with synchronous and begin/end APIs.
- Added direct-destination particle migration with debug ID/count validation.
- Added reusable communication buffers and optional performance counters.
- Added balanced and topology-aware process-grid heuristics as opt-in policies.
- Added install/export packaging, examples, tests, and integration documentation.

## 0.1.0

- Extracted Cartesian topology, neighbor discovery, and host MPI halo exchange
  from DeepScaleMD while preserving its tags and ordering.
