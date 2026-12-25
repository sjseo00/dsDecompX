// Verification of migration, halo exchange, and reverse exchange against references that do not use dsDecompX.
//
// Every particle is a function of its global id, so each rank can compute the whole particle set by itself and compare
// it with what the library delivered:
//   1. migration      every id is owned by exactly one rank, by the rank whose subdomain holds it, with unchanged data;
//                     the particles are placed anywhere in the box each time, so they cross several subdomains at once,
//                     and with periodic boundaries some start one or two box lengths outside the box
//   2. halo exchange  the ghosts of a rank are exactly the particle images inside the halo band around its subdomain
//   3. reverse        a registered field summed back from the ghosts equals the sum over the reference images
//   4. forces         a pair force computed once per pair and returned with reverse_halo equals the force from a loop
//                     over all particles with the minimum image
//   5. halo refresh   a refresh on the existing plan keeps the ghost order and moves the ghosts with their owners
// The same checks run on a fixed grid with a uniform distribution and with moving subdomain boundaries
// (GridPolicy::Dynamic) and a clustered distribution.
#pragma once

#include <dsdecompx.hpp>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace verification {

using Vec3 = std::array<double, 3>;

// Where the particle arrays live and how the library is driven. Host memory needs only allocate and release.
struct Memory {
    const char* name = "host";
    dsdecompx::ExecutionMode execution = dsdecompx::ExecutionMode::Host;
    dsdecompx::MemorySpace space = dsdecompx::MemorySpace::Host;
    dsdecompx::BackendSelection backend = dsdecompx::BackendSelection::Mpi;
    void* (*allocate)(std::size_t bytes) = nullptr;
    void (*release)(void* pointer) = nullptr;
    void (*synchronize)(dsdecompx::ExecutionStream stream) = nullptr;
    dsdecompx::ExecutionStream stream = nullptr;
};

struct Options {
    int particles = 8000;
    int epochs = 4;
    bool periodic = true;
    double box = 20.0;
    double halo = 2.5;
};

struct Arrays {
    std::size_t capacity = 0;
    double* r[3]{};
    double* v[3]{};
    double* f[3]{};
    double* mass = nullptr;
    double* charge = nullptr;
    int* type = nullptr;
    int* id = nullptr;
    double* tag = nullptr;    // registered field, three components
    int* species = nullptr;   // registered field
    double* acc = nullptr;    // registered field, target of reverse_exchange
};

struct Report {
    long long migrated = 0, lost = 0, duplicated = 0, misowned = 0, owned_data_errors = 0;
    long long ghosts = 0, ghost_missing = 0, ghost_extra = 0, ghost_data_errors = 0;
    long long reverse_errors = 0, force_errors = 0, refresh_errors = 0, boundary_moves = 0;
    double max_position_error = 0.0, max_reverse_error = 0.0, max_force_error = 0.0;
};

// One image of a particle in the halo band of this rank. code numbers the periodic shift (0 to 26).
struct Image {
    int id = 0;
    int code = 0;
    Vec3 position{};
    bool matched = false;
    std::size_t slot = 0;
};

constexpr double kTolerance = 1.0e-9;

template<class T>
T* allocate_array(const Memory& memory, std::size_t count) {
    T* pointer = static_cast<T*>(memory.allocate(count * sizeof(T)));
    std::fill(pointer, pointer + count, T{});
    return pointer;
}

inline Arrays allocate_arrays(const Memory& memory, std::size_t capacity) {
    Arrays a;
    a.capacity = capacity;
    for (int axis = 0; axis < 3; ++axis) {
        a.r[axis] = allocate_array<double>(memory, capacity);
        a.v[axis] = allocate_array<double>(memory, capacity);
        a.f[axis] = allocate_array<double>(memory, capacity);
    }
    a.mass = allocate_array<double>(memory, capacity);
    a.charge = allocate_array<double>(memory, capacity);
    a.type = allocate_array<int>(memory, capacity);
    a.id = allocate_array<int>(memory, capacity);
    a.tag = allocate_array<double>(memory, 3 * capacity);
    a.species = allocate_array<int>(memory, capacity);
    a.acc = allocate_array<double>(memory, capacity);
    return a;
}

inline void release_arrays(const Memory& memory, Arrays& a) {
    for (int axis = 0; axis < 3; ++axis) {
        memory.release(a.r[axis]);
        memory.release(a.v[axis]);
        memory.release(a.f[axis]);
    }
    memory.release(a.mass);
    memory.release(a.charge);
    memory.release(a.type);
    memory.release(a.id);
    memory.release(a.tag);
    memory.release(a.species);
    memory.release(a.acc);
    a = Arrays{};
}

inline void synchronize(const Memory& memory) {
    if (memory.synchronize) memory.synchronize(memory.stream);
}

inline std::uint64_t mix(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ull;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebull;
    return value ^ (value >> 31);
}

// Uniform number in [0, 1) that depends only on its arguments.
inline double uniform(int id, int epoch, int channel) {
    const std::uint64_t hash =
        mix(mix(mix(static_cast<std::uint64_t>(id)) + static_cast<std::uint64_t>(epoch)) +
            static_cast<std::uint64_t>(channel));
    return static_cast<double>(hash >> 11) * (1.0 / 9007199254740992.0);
}

// Position that particle id is given at the start of an epoch, before the library wraps it.
inline Vec3 target(const Options& options, int id, int epoch, bool clustered) {
    Vec3 p{};
    for (int axis = 0; axis < 3; ++axis) {
        double u = uniform(id, epoch, axis);
        if (clustered) u *= u;
        p[axis] = options.box * u;
    }
    if (options.periodic) {
        const int shift = static_cast<int>(
            mix(static_cast<std::uint64_t>(id) * 31u + static_cast<std::uint64_t>(epoch)) % 9u) - 2;
        if (shift != 0 && shift <= 2) p[id % 3] += shift * options.box;
    }
    return p;
}

inline Vec3 wrapped(const Options& options, Vec3 p) {
    if (!options.periodic) return p;
    for (double& value : p) value -= std::floor(value / options.box) * options.box;
    return p;
}

// All attribute values are exact in double precision, so they are compared with ==.
inline void set_attributes(Arrays& a, std::size_t slot, int id) {
    a.v[0][slot] = 0.5 * id;
    a.v[1][slot] = -1.0 * id;
    a.v[2][slot] = 1.0;
    a.mass[slot] = 1.0 + id % 5;
    a.charge[slot] = (id % 3) - 1.0;
    a.type[slot] = id % 4;
    a.id[slot] = id;
    a.tag[3 * slot] = id + 0.25;
    a.tag[3 * slot + 1] = 2.0 * id;
    a.tag[3 * slot + 2] = -1.0 * id;
    a.species[slot] = (id * 7) % 1000;
    a.acc[slot] = 0.0;
}

inline bool attributes_match(const Arrays& a, std::size_t slot, int id) {
    return a.v[0][slot] == 0.5 * id && a.v[1][slot] == -1.0 * id && a.v[2][slot] == 1.0 &&
           a.mass[slot] == 1.0 + id % 5 && a.charge[slot] == (id % 3) - 1.0 && a.type[slot] == id % 4 &&
           a.tag[3 * slot] == id + 0.25 && a.tag[3 * slot + 1] == 2.0 * id && a.tag[3 * slot + 2] == -1.0 * id &&
           a.species[slot] == (id * 7) % 1000;
}

// 1. Every id is owned once, by the rank whose subdomain holds it, with unchanged data.
inline void check_owned(const Options& options, const dsdecompx::Decomp& decomp, const Arrays& a, std::size_t owned,
                        const std::vector<Vec3>& reference, Report& report) {
    const dsdecompx::LocalDomain local = decomp.topology().local_domain();
    const int rank = decomp.topology().rank();
    std::vector<int> seen(static_cast<std::size_t>(options.particles), 0);
    std::vector<int> total(static_cast<std::size_t>(options.particles), 0);
    for (std::size_t i = 0; i < owned; ++i) {
        const int id = a.id[i];
        if (id < 0 || id >= options.particles) {
            ++report.owned_data_errors;
            continue;
        }
        ++seen[static_cast<std::size_t>(id)];
        const Vec3 p{a.r[0][i], a.r[1][i], a.r[2][i]};
        bool data = attributes_match(a, i, id);
        bool inside = true;
        for (int axis = 0; axis < 3; ++axis) {
            data = data && std::abs(p[axis] - reference[static_cast<std::size_t>(id)][axis]) <= kTolerance;
            inside = inside && p[axis] >= local.lower[axis] && p[axis] < local.upper[axis];
        }
        if (!data) ++report.owned_data_errors;
        if (!inside || decomp.owner_rank(p) != rank) ++report.misowned;
    }
    MPI_Allreduce(seen.data(), total.data(), options.particles, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) {
        for (const int count : total) {
            if (count == 0) ++report.lost;
            if (count > 1) ++report.duplicated;
        }
    }
}

// The images that must be ghosts of this rank: inside the halo band around its subdomain. An axis with one subdomain has
// no band, because the library sends no ghosts along it.
inline std::vector<Image> reference_ghosts(const Options& options, const dsdecompx::Decomp& decomp,
                                           const std::vector<Vec3>& reference) {
    const dsdecompx::LocalDomain local = decomp.topology().local_domain();
    const dsdecompx::Vec3i dims = decomp.topology().dimensions();
    int range[3];
    for (int axis = 0; axis < 3; ++axis) range[axis] = options.periodic && dims[axis] > 1 ? 1 : 0;

    std::vector<Image> images;
    for (int id = 0; id < options.particles; ++id) {
        for (int sx = -range[0]; sx <= range[0]; ++sx) {
            for (int sy = -range[1]; sy <= range[1]; ++sy) {
                for (int sz = -range[2]; sz <= range[2]; ++sz) {
                    const int shift[3] = {sx, sy, sz};
                    Image image;
                    bool in_band = true, in_subdomain = true;
                    for (int axis = 0; axis < 3; ++axis) {
                        const double q = reference[static_cast<std::size_t>(id)][axis] + shift[axis] * options.box;
                        image.position[axis] = q;
                        const bool own = q >= local.lower[axis] && q < local.upper[axis];
                        const bool band = dims[axis] > 1
                            ? q > local.lower[axis] - options.halo && q < local.upper[axis] + options.halo
                            : own;
                        in_band = in_band && band;
                        in_subdomain = in_subdomain && own;
                    }
                    if (!in_band || in_subdomain) continue;
                    image.id = id;
                    image.code = (sx + 1) * 9 + (sy + 1) * 3 + (sz + 1);
                    images.push_back(image);
                }
            }
        }
    }
    return images;
}

// 2. The ghosts delivered by the library are exactly the reference images, with the data of their owners.
inline void check_ghosts(const Options& options, const Arrays& a, std::size_t owned, std::size_t ghosts,
                         std::vector<Image>& expected, Report& report) {
    // expected is ordered by id; first[id] is the index of the first image of that id.
    std::vector<std::size_t> first(static_cast<std::size_t>(options.particles) + 1, 0);
    for (const Image& image : expected) ++first[static_cast<std::size_t>(image.id) + 1];
    for (std::size_t id = 0; id < static_cast<std::size_t>(options.particles); ++id) first[id + 1] += first[id];

    for (std::size_t g = owned; g < owned + ghosts; ++g) {
        const int id = a.id[g];
        bool found = false;
        if (id >= 0 && id < options.particles) {
            const std::size_t begin = first[static_cast<std::size_t>(id)];
            const std::size_t end = first[static_cast<std::size_t>(id) + 1];
            for (std::size_t k = begin; k < end && !found; ++k) {
                Image& image = expected[k];
                if (image.matched) continue;
                double error = 0.0;
                for (int axis = 0; axis < 3; ++axis) {
                    error = std::max(error, std::abs(a.r[axis][g] - image.position[axis]));
                }
                if (error > kTolerance) continue;
                image.matched = true;
                image.slot = g;
                found = true;
                report.max_position_error = std::max(report.max_position_error, error);
                if (!attributes_match(a, g, id)) ++report.ghost_data_errors;
            }
        }
        if (!found) ++report.ghost_extra;
    }
    for (const Image& image : expected) {
        if (!image.matched) ++report.ghost_missing;
    }
    report.ghosts += static_cast<long long>(ghosts);
}

// Sums of these weights are exact in double precision.
inline double weight(int rank, int code) { return 1.0 + 0.125 * rank + 0.03125 * code; }

// 3. A registered field summed back from the ghosts equals the sum over the reference images on all ranks.
inline void check_reverse(const Options& options, dsdecompx::Decomp& decomp, dsdecompx::ParticleInfo& particles,
                          const Memory& memory, Arrays& a, std::size_t owned, std::size_t ghosts,
                          const std::vector<Image>& expected, Report& report) {
    const int rank = decomp.topology().rank();
    std::vector<double> local(static_cast<std::size_t>(options.particles), 0.0);
    std::vector<double> global(static_cast<std::size_t>(options.particles), 0.0);
    std::fill(a.acc, a.acc + owned + ghosts, 0.0);
    for (const Image& image : expected) {
        local[static_cast<std::size_t>(image.id)] += weight(rank, image.code);
        if (image.matched) a.acc[image.slot] = weight(rank, image.code);
    }
    MPI_Allreduce(local.data(), global.data(), options.particles, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    decomp.reverse_exchange(particles, {{"acc", dsdecompx::ReduceOp::Sum}}, memory.stream);
    synchronize(memory);

    for (std::size_t i = 0; i < owned; ++i) {
        const int id = a.id[i];
        if (id < 0 || id >= options.particles) continue;
        const double error = std::abs(a.acc[i] - global[static_cast<std::size_t>(id)]);
        report.max_reverse_error = std::max(report.max_reverse_error, error);
        if (error > kTolerance) ++report.reverse_errors;
    }
}

// 4. Pair force with a cutoff equal to the halo width. Each pair is computed once: a pair of an owned particle and a
// ghost is computed by the rank that owns the particle with the smaller id, and reverse_halo returns the part that was
// added to the ghost. The reference is a loop over all particles with the minimum image.
inline void check_forces(const Options& options, dsdecompx::Decomp& decomp, dsdecompx::ParticleInfo& particles,
                         const Memory& memory, Arrays& a, std::size_t owned, std::size_t ghosts,
                         const std::vector<Vec3>& reference, Report& report) {
    const dsdecompx::Vec3i dims = decomp.topology().dimensions();
    const std::size_t count = owned + ghosts;
    const double cutoff2 = options.halo * options.halo;
    // Along an axis with one subdomain there are no ghosts, so the application applies the minimum image itself.
    bool fold[3];
    for (int axis = 0; axis < 3; ++axis) {
        fold[axis] = options.periodic && dims[axis] == 1;
        std::fill(a.f[axis], a.f[axis] + count, 0.0);
    }
    for (std::size_t i = 0; i < owned; ++i) {
        for (std::size_t j = i + 1; j < count; ++j) {
            if (j >= owned && a.id[i] > a.id[j]) continue;
            double d[3];
            double r2 = 0.0;
            for (int axis = 0; axis < 3; ++axis) {
                d[axis] = a.r[axis][i] - a.r[axis][j];
                if (fold[axis]) d[axis] -= options.box * std::round(d[axis] / options.box);
                r2 += d[axis] * d[axis];
            }
            if (r2 >= cutoff2 || r2 == 0.0) continue;
            const double r = std::sqrt(r2);
            const double scale = (options.halo - r) / r;
            for (int axis = 0; axis < 3; ++axis) {
                a.f[axis][i] += scale * d[axis];
                a.f[axis][j] -= scale * d[axis];
            }
        }
    }
    decomp.reverse_halo(particles, memory.stream);
    synchronize(memory);

    for (std::size_t i = 0; i < owned; ++i) {
        const int id = a.id[i];
        if (id < 0 || id >= options.particles) continue;
        const Vec3& p = reference[static_cast<std::size_t>(id)];
        double sum[3] = {0.0, 0.0, 0.0};
        for (int other = 0; other < options.particles; ++other) {
            if (other == id) continue;
            const Vec3& q = reference[static_cast<std::size_t>(other)];
            double d[3];
            double r2 = 0.0;
            for (int axis = 0; axis < 3; ++axis) {
                d[axis] = p[axis] - q[axis];
                if (options.periodic) d[axis] -= options.box * std::round(d[axis] / options.box);
                r2 += d[axis] * d[axis];
            }
            if (r2 >= cutoff2 || r2 == 0.0) continue;
            const double r = std::sqrt(r2);
            const double scale = (options.halo - r) / r;
            for (int axis = 0; axis < 3; ++axis) sum[axis] += scale * d[axis];
        }
        double error = 0.0;
        for (int axis = 0; axis < 3; ++axis) error = std::max(error, std::abs(a.f[axis][i] - sum[axis]));
        report.max_force_error = std::max(report.max_force_error, error);
        if (error > kTolerance) ++report.force_errors;
    }
}

// 5. A refresh on the existing plan keeps the ghost count, order, and ids, and the ghosts follow their owners.
inline void check_refresh(dsdecompx::Decomp& decomp, dsdecompx::ParticleInfo& particles, const Memory& memory,
                          Arrays& a, std::size_t owned, std::size_t ghosts, int epoch, Report& report) {
    std::vector<int> ids(ghosts);
    std::vector<Vec3> before(ghosts);
    for (std::size_t g = 0; g < ghosts; ++g) {
        ids[g] = a.id[owned + g];
        before[g] = Vec3{a.r[0][owned + g], a.r[1][owned + g], a.r[2][owned + g]};
    }
    const auto drift = [epoch](int id, int axis) { return 0.05 * (uniform(id, epoch, 10 + axis) - 0.5); };
    for (std::size_t i = 0; i < owned; ++i) {
        for (int axis = 0; axis < 3; ++axis) a.r[axis][i] += drift(a.id[i], axis);
        a.v[2][i] += 1.0;
    }
    const dsdecompx::HaloResult refreshed =
        decomp.exchange_halo(particles, dsdecompx::HaloExchangeOptions{false, memory.stream});
    synchronize(memory);

    if (refreshed.ghost_count != ghosts) {
        ++report.refresh_errors;
    } else {
        for (std::size_t g = 0; g < ghosts; ++g) {
            const std::size_t slot = owned + g;
            bool same = a.id[slot] == ids[g] && a.v[2][slot] == 2.0;
            for (int axis = 0; axis < 3; ++axis) {
                same = same &&
                       std::abs(a.r[axis][slot] - before[g][axis] - drift(ids[g], axis)) <= kTolerance;
            }
            if (!same) ++report.refresh_errors;
        }
    }
    for (std::size_t i = 0; i < owned; ++i) a.v[2][i] -= 1.0;
}

// One phase: options.epochs rounds of placing the particles, migrating, and checking. The dynamic phase uses a clustered
// distribution and moves the subdomain boundaries with rebalance() in every round, with the particle count as the load in
// even rounds and an application load (RebalanceOptions::local_work) in odd rounds.
inline Report run_phase(const Options& options, const Memory& memory, dsdecompx::Decomp& decomp,
                        dsdecompx::ParticleInfo& particles, Arrays& a, bool dynamic) {
    const int rank = decomp.topology().rank();
    Report report;
    std::vector<Vec3> reference(static_cast<std::size_t>(options.particles));
    for (int epoch = 0; epoch < options.epochs; ++epoch) {
        std::size_t owned = particles.owned_count();
        for (int id = 0; id < options.particles; ++id) {
            reference[static_cast<std::size_t>(id)] = wrapped(options, target(options, id, epoch, dynamic));
        }
        for (std::size_t i = 0; i < owned; ++i) {
            const Vec3 p = target(options, a.id[i], epoch, dynamic);
            for (int axis = 0; axis < 3; ++axis) a.r[axis][i] = p[axis];
        }

        const auto cuts_before = decomp.topology().axis_cuts();
        dsdecompx::MigrationResult moved = decomp.migrate(particles, memory.stream);
        synchronize(memory);
        report.migrated += static_cast<long long>(moved.sent_count);
        if (dynamic) {
            dsdecompx::RebalanceOptions rebalance;
            rebalance.force = true;
            // Odd rounds pass an application load instead of the particle count (here the count times 1, 2, or 3,
            // depending on the rank), so the boundaries also move by a load that the library did not compute.
            if (epoch % 2 == 1) {
                rebalance.local_work = static_cast<double>(particles.owned_count()) * static_cast<double>(1 + rank % 3);
            }
            moved = decomp.rebalance(particles, rebalance, memory.stream).migration;
            synchronize(memory);
            report.migrated += static_cast<long long>(moved.sent_count);
            if (rank == 0 && cuts_before != decomp.topology().axis_cuts()) ++report.boundary_moves;
        }
        owned = particles.owned_count();
        check_owned(options, decomp, a, owned, reference, report);

        const dsdecompx::HaloResult halo =
            decomp.exchange_halo(particles, dsdecompx::HaloExchangeOptions{true, memory.stream});
        synchronize(memory);
        const std::size_t ghosts = halo.ghost_count;
        std::vector<Image> expected = reference_ghosts(options, decomp, reference);
        check_ghosts(options, a, owned, ghosts, expected, report);
        check_reverse(options, decomp, particles, memory, a, owned, ghosts, expected, report);
        check_forces(options, decomp, particles, memory, a, owned, ghosts, reference, report);
        check_refresh(decomp, particles, memory, a, owned, ghosts, epoch, report);
    }
    return report;
}

inline bool print_report(const Options& options, const Memory& memory, const char* phase, const Report& local) {
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    long long counts[13] = {local.migrated, local.lost, local.duplicated, local.misowned, local.owned_data_errors,
                            local.ghosts, local.ghost_missing, local.ghost_extra, local.ghost_data_errors,
                            local.reverse_errors, local.force_errors, local.refresh_errors, local.boundary_moves};
    long long total[13] = {};
    double maxima[3] = {local.max_position_error, local.max_reverse_error, local.max_force_error};
    double largest[3] = {};
    MPI_Allreduce(counts, total, 13, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(maxima, largest, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    long long errors = 0;
    for (const int index : {1, 2, 3, 4, 6, 7, 8, 9, 10, 11}) errors += total[index];
    if (rank == 0) {
        std::printf(
            "VERIFY memory=%s backend=%s ranks=%d periodic=%d phase=%s particles=%d epochs=%d migrated=%lld "
            "lost=%lld duplicated=%lld misowned=%lld owned_data_errors=%lld ghosts=%lld ghost_missing=%lld "
            "ghost_extra=%lld ghost_data_errors=%lld max_ghost_position_error=%.3e reverse_errors=%lld "
            "max_reverse_error=%.3e force_errors=%lld max_force_error=%.3e refresh_errors=%lld boundary_moves=%lld "
            "result=%s\n",
            memory.name, dsdecompx::backend_selection_name(memory.backend), size, options.periodic ? 1 : 0, phase,
            options.particles, options.epochs, total[0], total[1], total[2], total[3], total[4], total[5], total[6],
            total[7], total[8], largest[0], total[9], largest[1], total[10], largest[2], total[11], total[12],
            errors ? "FAILED" : "PASSED");
        std::fflush(stdout);
    }
    return errors == 0;
}

// The library must refuse a halo that is wider than the narrowest subdomain along a divided axis, both when a Decomp is
// created and in set_halo_width(), and must accept a halo exactly as wide as that subdomain. The check is part of the
// topology and does not depend on the transport, so it uses host execution with MPI. Needs two or more ranks.
inline bool check_halo_width_guard(const Options& options, const Memory& memory) {
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size < 2) return true;
    auto make_config = [&](double halo) {
        dsdecompx::Config config;
        config.execution = dsdecompx::ExecutionMode::Host;
        config.advanced.read_environment = false;
        config.domain.upper = {options.box, options.box, options.box};
        config.domain.periodic = {options.periodic, options.periodic, options.periodic};
        config.halo.width = halo;
        return config;
    };
    int wrong = 0;
    double narrowest = options.box;
    {
        dsdecompx::Decomp decomp(MPI_COMM_WORLD, make_config(options.halo));
        const auto& dims = decomp.topology().dimensions();
        for (int axis = 0; axis < 3; ++axis) {
            if (dims[axis] > 1) narrowest = std::min(narrowest, options.box / dims[axis]);
        }
        try {
            decomp.set_halo_width(1.01 * narrowest);
            ++wrong;                                  // accepted a halo that is too wide
        } catch (const std::invalid_argument&) {
        }
        try {
            decomp.set_halo_width(narrowest);
        } catch (const std::invalid_argument&) {
            ++wrong;                                  // refused a halo exactly as wide as the narrowest subdomain
        }
    }
    try {
        dsdecompx::Decomp decomp(MPI_COMM_WORLD, make_config(1.01 * narrowest));
        ++wrong;
    } catch (const std::invalid_argument&) {
    }
    int total = 0;
    MPI_Allreduce(&wrong, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) {
        std::printf("VERIFY memory=%s backend=%s ranks=%d periodic=%d phase=halo_width_check narrowest=%.4f errors=%d "
                    "result=%s\n",
                    memory.name, dsdecompx::backend_selection_name(memory.backend), size, options.periodic ? 1 : 0,
                    narrowest, total, total ? "FAILED" : "PASSED");
        std::fflush(stdout);
    }
    return total == 0;
}

// Runs both phases with one Decomp. Arguments after the program name (and after the backend name of the CUDA program):
//   particles  epochs  periodic(0|1)
// memory.stream may be empty on entry: create_stream is called after the Decomp exists, because the library selects the
// GPU of the rank when the Decomp is created.
inline int run(Memory memory, int argc, char** argv, int first_argument,
               dsdecompx::ExecutionStream (*create_stream)() = nullptr,
               void (*destroy_stream)(dsdecompx::ExecutionStream) = nullptr) {
    Options options;
    if (argc > first_argument) options.particles = std::atoi(argv[first_argument]);
    if (argc > first_argument + 1) options.epochs = std::atoi(argv[first_argument + 1]);
    if (argc > first_argument + 2) options.periodic = std::atoi(argv[first_argument + 2]) != 0;

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    bool passed = check_halo_width_guard(options, memory);
    {
        dsdecompx::Config config;
        config.execution = memory.execution;
        config.advanced.selection = memory.backend;
        config.advanced.read_environment = false;
        if (memory.execution == dsdecompx::ExecutionMode::Cuda) {
            config.advanced.cuda_device = dsdecompx::kCudaDeviceByLocalRank;
        }
        config.domain.upper = {options.box, options.box, options.box};
        config.domain.periodic = {options.periodic, options.periodic, options.periodic};
        config.halo.width = options.halo;
        // The boundaries move only in explicit rebalance() calls, so the first phase keeps the uniform grid.
        config.grid_policy = dsdecompx::GridPolicy::Dynamic;
        config.dynamic.interval = 0;
        dsdecompx::Decomp decomp(MPI_COMM_WORLD, config);
        if (create_stream) memory.stream = create_stream();

        // A rank can own every particle and hold several images of each as ghosts.
        const std::size_t capacity = 4 * static_cast<std::size_t>(options.particles) + 64;
        Arrays a = allocate_arrays(memory, capacity);
        std::size_t owned = 0;
        for (int id = rank; id < options.particles; id += size) set_attributes(a, owned++, id);
        {
            dsdecompx::ParticleInfo particles = dsdecompx::ParticleInfo::external(memory.space, capacity, owned);
            particles.positions(a.r[0], a.r[1], a.r[2])
                .velocities(a.v[0], a.v[1], a.v[2])
                .forces(a.f[0], a.f[1], a.f[2])
                .properties(a.mass, a.charge, a.type, a.id);
            particles.add_field<double>("tag", a.tag, capacity, 3)
                .add_field<int>("species", a.species, capacity)
                .add_field<double>("acc", a.acc, capacity);

            const Report fixed = run_phase(options, memory, decomp, particles, a, false);
            passed = print_report(options, memory, "fixed", fixed) && passed;
            const Report dynamic = run_phase(options, memory, decomp, particles, a, true);
            passed = print_report(options, memory, "dynamic", dynamic) && passed;
        }
        release_arrays(memory, a);
        if (destroy_stream) destroy_stream(memory.stream);
    }
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}

} // namespace verification
