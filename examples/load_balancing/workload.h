// workload.h -- Particle placement and motion, built on random.h.
#pragma once

#include "random.h"
#include <cmath>

// ---- Block placement: one rank holds one cube of edge side, and the particle density is 1.
// The box has open boundaries. A particle that leaves the box is reflected back.
CPU_AND_GPU inline double block_position(long long id, int axis, double lower, double side)
{
    return lower + side * random_start(id, axis);
}

CPU_AND_GPU inline double move_inside(double x, long long id, long long step, int axis, double move, double edge)
{
    x += move * random_move(id, step, axis);
    if (x < 0) x = -x;
    if (x >= edge) x = 2 * edge - x;
    if (x < 0) x = 0;
    if (x >= edge) x = edge * (1.0 - 1e-12);
    return x;
}

// ---- Cluster placement: a part of the particles forms one cluster (Gaussian), and the others are uniformly distributed.
CPU_AND_GPU inline double gaussian(long long id, int axis)
{
    double u1 = random01(6ULL * id + 2 * axis) + 1e-12;
    double u2 = random01(6ULL * id + 2 * axis + 1);
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

// A particle with id < blob_count belongs to the cluster (around center), the others have fixed positions. Periodic wrapping puts them in the box.
CPU_AND_GPU inline double blob_position(long long id, int axis, double edge, double center, double sigma, long long blob_count)
{
    double p = id < blob_count ? center + sigma * gaussian(id, axis) : edge * random_start(id, axis);
    return p - edge * floor(p / edge);
}

// ---- Drift placement: the particles start uniformly distributed and all move toward 0 along drift_axis. shrink goes from 1 at the
// start to 1 - drift at the end, so the particles finally fill only the first (1 - drift) of the box along that axis.
CPU_AND_GPU inline double drift_position(long long id, int axis, double edge, double shrink, int drift_axis)
{
    double p = edge * random_start(id, axis);
    return axis == drift_axis ? p * shrink : p;
}

// ---- Weighted random walk (pattern=2): the particles start uniformly distributed. Every step each particle moves randomly (up to
// one spacing along each axis), and on average it is pushed toward the corner at 0 with a different weight along each axis
// (weight[axis] = fraction of the box an average particle leaves by the end). Every particle has its own speed (0.6 to 1.4 of the
// average), so the cloud piles up unevenly against the walls. progress goes from 0 at the start to 1 at the end.
CPU_AND_GPU inline double weighted_walk_position(long long id, int axis, double edge, double progress, long long step)
{
    const double weight[3] = {0.20, 0.35, 0.50};
    double speed = 0.6 + 0.8 * random01(7ULL * id + 5);
    double factor = fmax(1.0 - weight[axis] * speed * progress, 0.02);
    double p = edge * random_start(id, axis) * factor + random_move(id, step, axis);
    if (p < 0) p = -p;                                  // reflected at the walls
    if (p >= edge) p = 2 * edge - p;
    return fmin(fmax(p, 0.0), edge * (1.0 - 1e-12));
}
