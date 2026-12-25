// Dynamic load balancing (GridPolicy::Dynamic). Particles are clustered on one side, and the run with fixed subdomains is compared with the run
// with moving subdomain boundaries.
//
// 70% of the particles form one cluster (Gaussian) that moves slowly along the diagonal of the box. The other 30% are uniformly distributed.
// With fixed subdomains, the rank that holds the cluster gets most of the work. With dynamic=1 the subdomain boundaries follow the cluster.
// By default every particle performs the same amount of work (work), so the rank with the most particles is the slowest.
// With cluster_cost=c the cluster particles perform c times as much work as the others, so the particle count is no longer the load.
// dynamic=2 then moves the boundaries by the measured compute time of each rank (Decomp::rebalance with RebalanceOptions::local_work).
//
// pattern=1 replaces the cluster: the particles start uniformly distributed and all move toward one side during the run (drift = the
// fraction of the box they leave), along the axis that is divided among the most ranks, so they pile up on that side.
// pattern=2: the particles start uniformly distributed, move randomly every step, and are pushed toward one corner with a different
// weight along each axis and a different speed for each particle (workload.h, weighted_walk_position).
//
// Run:  srun -n 16 ./load_balancing gpu=1 particles_total=64000000 dynamic=0
//       srun -n 16 ./load_balancing gpu=1 particles_total=64000000 dynamic=1
#include <dsdecompx.hpp>
#include "workload.h"

#include <cuda_runtime.h>
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

// Position of particle n in this step: pattern 0 = cluster around center (the others at fixed positions), 1 = drift toward 0 along
// drift_axis, 2 = weighted random walk toward the corner at 0.
__host__ __device__ inline double position_of(long long n, int axis, int pattern, double edge, double center, double sigma,
                                              long long blob_count, double shrink, int drift_axis, double progress, int step)
{
    if (pattern == 2) return weighted_walk_position(n, axis, edge, progress, step);
    return pattern == 1 ? drift_position(n, axis, edge, shrink, drift_axis) : blob_position(n, axis, edge, center, sigma, blob_count);
}

__global__ void set_positions(double* x, double* y, double* z, const int* id, int count, int pattern, double edge,
                              double center, double sigma, long long blob_count, double shrink, int drift_axis, double progress,
                              int step)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    long long n = id[i];
    x[i] = position_of(n, 0, pattern, edge, center, sigma, blob_count, shrink, drift_axis, progress, step);
    y[i] = position_of(n, 1, pattern, edge, center, sigma, blob_count, shrink, drift_axis, progress, step);
    z[i] = position_of(n, 2, pattern, edge, center, sigma, blob_count, shrink, drift_axis, progress, step);
}

// Work of particle n: work for the uniform particles, work * cluster_cost for the cluster particles (n < blob_count)
__host__ __device__ inline int work_of(long long n, int work, double cluster_cost, long long blob_count)
{
    return n < blob_count ? (int)(work * cluster_cost) : work;
}

__global__ void compute_work(double* result, const int* id, int count, int work, double cluster_cost, long long blob_count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    double v = i;
    int n = work_of(id[i], work, cluster_cost, blob_count);
    for (int k = 0; k < n; k++) v = v * 0.999999 + 0.5;
    result[i] = v;
}

// Every stride-th owned particle (by id) with its owner rank, gathered on rank 0 and written as "x y z rank" lines to
// snapshot_pattern<p>_dynamic<d>_ranks<n>_step<s>.txt (for the pictures of the particles and the subdomains).
void write_snapshot(dsdecompx::ParticleInfo& particles, bool use_gpu, long long stride, int rank, int ranks, int pattern,
                    int dynamic, int step)
{
    int count = particles.owned_count();
    std::vector<double> x(count), y(count), z(count);
    std::vector<int> id(count);
    if (use_gpu) {
        cudaMemcpy(x.data(), particles.x_data(), count * sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(y.data(), particles.y_data(), count * sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(z.data(), particles.z_data(), count * sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(id.data(), particles.global_id_data(), count * sizeof(int), cudaMemcpyDeviceToHost);
    } else {
        std::copy(particles.x_data(), particles.x_data() + count, x.begin());
        std::copy(particles.y_data(), particles.y_data() + count, y.begin());
        std::copy(particles.z_data(), particles.z_data() + count, z.begin());
        std::copy(particles.global_id_data(), particles.global_id_data() + count, id.begin());
    }
    std::vector<float> mine;
    for (int i = 0; i < count; i++)
        if (id[i] % stride == 0) mine.insert(mine.end(), {(float)x[i], (float)y[i], (float)z[i], (float)rank});
    int size = mine.size();
    std::vector<int> sizes(ranks), offsets(ranks);
    MPI_Gather(&size, 1, MPI_INT, sizes.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
    int all = 0;
    for (int r = 0; r < ranks; r++) {
        offsets[r] = all;
        all += sizes[r];
    }
    std::vector<float> points(rank == 0 ? all : 0);
    MPI_Gatherv(mine.data(), size, MPI_FLOAT, points.data(), sizes.data(), offsets.data(), MPI_FLOAT, 0, MPI_COMM_WORLD);
    if (rank != 0) return;
    char name[128];
    snprintf(name, sizeof(name), "snapshot_pattern%d_dynamic%d_ranks%d_step%d.txt", pattern, dynamic, ranks, step);
    FILE* file = fopen(name, "w");
    for (int k = 0; k < all; k += 4)
        fprintf(file, "%.3f %.3f %.3f %d\n", points[k], points[k + 1], points[k + 2], (int)points[k + 3]);
    fclose(file);
}

int main(int argc, char** argv)
{
    // Select the GPU before MPI_Init: a GPU-aware MPI must see at init the GPU that is used, or it switches off the direct
    // GPU-to-GPU transfers inside a node.
    bool select_gpu = true;
    for (int i = 1; i < argc; i++)
        if (std::string(argv[i]) == "gpu=0") select_gpu = false;
    if (select_gpu) {
        const char* local_id = std::getenv("SLURM_LOCALID");
        cudaSetDevice(local_id ? std::atoi(local_id) : 0);
    }
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0, ranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

    std::map<std::string, double> setting = {
        {"gpu", 1},                  // 1: GPU, 0: CPU
        {"particles_total", 8000000},
        {"dynamic", 0},              // 0: fixed subdomains, 1: dynamic boundaries by particle count, 2: by the measured compute time of each rank
        {"pattern", 0},              // 0: moving cluster, 1: uniform start, all particles move toward one side,
                                     // 2: uniform start, weighted random walk toward one corner (different weight per axis)
        {"drift", 0.75},             // with pattern=1, the fraction of the box that the particles leave by the last step
        {"cluster_cost", 1},         // work of a cluster particle relative to the other particles
        {"blob_fraction", 0.7},      // fraction of the particles in the cluster
        {"blob_sigma", 0.15},        // size of the cluster (fraction of the box edge). A small value puts the particles on few ranks, and the imbalance grows with
                                 // the number of ranks (0.06 gives 38 times the mean on 128 GPUs, and one halo message exceeds the 2 GB limit of an MPI int).
                                 // 0.15 gives about 4 times the mean independent of the number of ranks.
        {"work", 2000},              // work per particle; on the GPU use 1e5 or more so that the computation exceeds the communication
        {"halo", 2.5},
        {"rebuild_every", 10},
        {"interval", 1},             // with dynamic=1, check the imbalance every N migrations (0 = no automatic repartitioning)
        {"threshold", 1.10},         // move the boundaries when (busiest rank) / (mean) exceeds this value
        {"relaxation", 0.5},         // fraction of the way to the new boundaries that is moved at once
        {"steps", 400},
        {"print_every", 10},
        {"snapshot_stride", 0},      // >0: at the first and the last step write every N-th particle (by id) with its owner rank to a file
    };
    for (int i = 1; i < argc; i++) {
        char name[64];
        double value;
        if (sscanf(argv[i], "%63[^=]=%lf", name, &value) != 2 || setting.count(name) == 0) {
            if (rank == 0) printf("unknown setting: %s\n", argv[i]);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        setting[name] = value;
    }
    bool use_gpu = setting["gpu"] == 1;
    int dynamic = (int)setting["dynamic"];
    double cluster_cost = setting["cluster_cost"];
    int pattern = (int)setting["pattern"];
    int steps = (int)setting["steps"];
    int rebuild_every = (int)setting["rebuild_every"];
    int work = (int)setting["work"];

    long long total = (long long)setting["particles_total"];
    long long blob_count = pattern >= 1 ? 0 : (long long)(setting["blob_fraction"] * total);   // no cluster with pattern=1
    int owned = total / ranks + (rank < total % ranks ? 1 : 0);
    int first_id = rank * (total / ranks) + std::min<long long>(rank, total % ranks);
    double edge = std::cbrt((double)total);
    double sigma = setting["blob_sigma"] * edge;

    dsdecompx::Config config;
    config.domain.upper = {edge, edge, edge};
    config.halo.width = setting["halo"];
    config.advanced.read_environment = false;
    config.grid_policy = dynamic ? dsdecompx::GridPolicy::Dynamic : dsdecompx::GridPolicy::Balanced;
    config.dynamic.interval = dynamic == 2 ? 0 : (std::size_t)setting["interval"];   // dynamic=2 calls rebalance itself
    config.dynamic.imbalance_threshold = setting["threshold"];
    config.dynamic.relaxation = setting["relaxation"];
    if (use_gpu) {
        config.execution = dsdecompx::ExecutionMode::Cuda;
        config.advanced.cuda_device = dsdecompx::kCudaDeviceByLocalRank;
    } else {
        config.execution = dsdecompx::ExecutionMode::Host;
    }
    {
        dsdecompx::Decomp decomp(MPI_COMM_WORLD, config);
        const auto dims = decomp.topology().dimensions();
        int drift_axis = 0;                                     // pattern=1 moves the particles along the axis with the most ranks
        for (int a = 1; a < 3; a++)
            if (dims[a] > dims[drift_axis]) drift_axis = a;

        // At first the particles are divided among the ranks in the order of their id. The first migrate sends them to their subdomains.
        dsdecompx::ParticleInfo particles = dsdecompx::ParticleInfo::allocate(
            use_gpu ? dsdecompx::MemorySpace::CudaDevice : dsdecompx::MemorySpace::Host, owned);
        std::vector<int> ids(owned);
        for (int i = 0; i < owned; i++) ids[i] = first_id + i;
        cudaMemcpy(particles.global_id_data(), ids.data(), owned * sizeof(int), cudaMemcpyDefault);

        cudaStream_t stream = nullptr;                          // CUDA migrate/halo need an explicit stream
        if (use_gpu) cudaStreamCreate(&stream);

        double sum_step = 0, sum_compute = 0, sum_rebalance = 0, sum_halo = 0, sum_imbalance = 0, sum_load_imbalance = 0;
        int measured = 0, measured_rebuild = 0;
        double last_compute_ms = 0;                             // compute time of this rank in the last step (the load for dynamic=2)
        for (int step = 0; step < steps; step++) {
            bool rebuild = (step % rebuild_every == 0);
            double center = edge * (0.25 + 0.5 * step / steps);       // the center of the cluster moves along the diagonal from 0.25 to 0.75
            double shrink = 1.0 - setting["drift"] * step / steps;     // pattern=1: the particles fill [0, shrink * edge) along drift_axis
            int count = particles.owned_count();
            if (use_gpu && count > 0) {                         // a rank can hold no particles (pattern=1 with fixed boundaries)
                set_positions<<<(count + 255) / 256, 256>>>(particles.x_data(), particles.y_data(), particles.z_data(),
                                                            particles.global_id_data(), count, pattern, edge, center, sigma, blob_count,
                                                            shrink, drift_axis, (double)step / steps, step);
                cudaDeviceSynchronize();
            } else if (!use_gpu) {
                for (int i = 0; i < count; i++) {
                    long long n = particles.global_id_data()[i];
                    particles.x_data()[i] = position_of(n, 0, pattern, edge, center, sigma, blob_count, shrink, drift_axis, (double)step / steps, step);
                    particles.y_data()[i] = position_of(n, 1, pattern, edge, center, sigma, blob_count, shrink, drift_axis, (double)step / steps, step);
                    particles.z_data()[i] = position_of(n, 2, pattern, edge, center, sigma, blob_count, shrink, drift_axis, (double)step / steps, step);
                }
            }
            MPI_Barrier(MPI_COMM_WORLD);

            // migrate (with dynamic=1 the subdomain boundaries are also moved when needed) and halo
            double time0 = MPI_Wtime();
            if (rebuild || step == 0) {
                if (dynamic == 2 && step > 0) {
                    dsdecompx::RebalanceOptions rebalance;
                    rebalance.local_work = last_compute_ms;
                    decomp.rebalance(particles, rebalance, stream);
                } else {
                    decomp.migrate(particles, stream);
                }
                if (use_gpu) cudaDeviceSynchronize();
            }
            double time1 = MPI_Wtime();
            dsdecompx::HaloExchangeOptions options;
            options.rebuild = rebuild || step == 0;
            options.stream = stream;
            decomp.exchange_halo(particles, options);
            if (use_gpu) cudaDeviceSynchronize();

            // The same amount of work for every particle
            double time2 = MPI_Wtime();
            count = particles.owned_count();
            if (use_gpu && count > 0) {
                compute_work<<<(count + 255) / 256, 256>>>(particles.fx_data(), particles.global_id_data(), count, work, cluster_cost,
                                                           blob_count);
                cudaDeviceSynchronize();
            } else if (!use_gpu) {
                for (int i = 0; i < count; i++) {
                    double v = i;
                    int n = work_of(particles.global_id_data()[i], work, cluster_cost, blob_count);
                    for (int k = 0; k < n; k++) v = v * 0.999999 + 0.5;
                    particles.fx_data()[i] = v;
                }
            }
            double time3 = MPI_Wtime();
            last_compute_ms = (time3 - time2) * 1000;
            double compute_sum_ms = 0;                                               // for the compute-time imbalance
            MPI_Reduce(&last_compute_ms, &compute_sum_ms, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

            // Slowest time over the ranks, and the number of particles of the rank that holds the most
            double local_ms[4] = {(time3 - time0) * 1000, (time3 - time2) * 1000, (time1 - time0) * 1000,   // step, compute, migrate (+ boundary move),
                                  (time2 - time1) * 1000};                                                   // halo
            double slowest_ms[4];
            MPI_Reduce(local_ms, slowest_ms, 4, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
            long long local_owned = particles.owned_count(), most_owned = 0, fewest_owned = 0;
            MPI_Reduce(&local_owned, &most_owned, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
            MPI_Reduce(&local_owned, &fewest_owned, 1, MPI_LONG_LONG, MPI_MIN, 0, MPI_COMM_WORLD);
            double fastest_compute_ms = 0;
            MPI_Reduce(&last_compute_ms, &fastest_compute_ms, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
            double imbalance = (double)most_owned / ((double)total / ranks);       // most loaded rank / mean
            double load_imbalance = slowest_ms[1] / std::max(compute_sum_ms / ranks, 1e-12);   // slowest compute time / mean compute time
            double count_min_max = (double)fewest_owned / std::max(most_owned, 1LL);          // fewest / most particles of a rank
            double time_min_max = fastest_compute_ms / std::max(slowest_ms[1], 1e-12);         // fastest / slowest compute time of a rank

            bool last = step == steps - 1;
            if (setting["snapshot_stride"] > 0 && (step == 0 || last))
                write_snapshot(particles, use_gpu, (long long)setting["snapshot_stride"], rank, ranks, pattern, dynamic, step);
            if (rank == 0 && (step % (int)setting["print_every"] == 0 || last)) {   // subdomain boundaries along each axis
                const auto& cuts = decomp.topology().axis_cuts();
                printf("CUTS dynamic=%d step=%d", dynamic, step);
                for (int a = 0; a < 3; a++) {
                    printf(" %c=", "xyz"[a]);
                    for (std::size_t k = 0; k < cuts[a].size(); k++) printf(k ? ",%.3f" : "%.3f", cuts[a][k]);
                }
                printf("\n");
            }

            if (rank == 0) {
                if (step % (int)setting["print_every"] == 0 || last)
                    printf("STEP dynamic=%d ranks=%d step=%d imbalance=%.3f load_imbalance=%.3f count_min_max=%.3f time_min_max=%.3f "
                           "step_ms=%.3f compute_ms=%.3f rebalance_ms=%.3f\n",
                           dynamic, ranks, step, imbalance, load_imbalance, count_min_max, time_min_max,
                           slowest_ms[0], slowest_ms[1], slowest_ms[2]);
                if (step >= steps / 2) {                     // average over the second half
                    sum_step += slowest_ms[0];
                    sum_compute += slowest_ms[1];
                    sum_halo += slowest_ms[3];
                    sum_imbalance += imbalance;
                    sum_load_imbalance += load_imbalance;
                    measured++;
                    if (rebuild) {                           // repartitioning happens only in the steps with migrate
                        sum_rebalance += slowest_ms[2];
                        measured_rebuild++;
                    }
                }
            }
        }
        if (rank == 0)
            printf("RESULT lib=dsdecompx pattern=%d dynamic=%d gpu=%d ranks=%d grid=%dx%dx%d particles=%lld cluster_cost=%.2f interval=%d threshold=%.2f relaxation=%.2f "
                   "imbalance=%.3f load_imbalance=%.3f step_ms=%.3f compute_ms=%.3f rebalance_ms=%.3f halo_ms=%.3f\n",
                   pattern, dynamic, (int)use_gpu, ranks, dims[0], dims[1], dims[2], total, cluster_cost, (int)setting["interval"], setting["threshold"], setting["relaxation"],
                   sum_imbalance / measured, sum_load_imbalance / measured, sum_step / measured, sum_compute / measured, sum_rebalance / std::max(measured_rebuild, 1),
                   sum_halo / measured);
    }
    MPI_Finalize();
    return 0;
}
