/*
 * dot_omp.c - Parallel dot product with OpenMP (shared memory)
 *
 * PCAM:
 *   Partition    : each product x[i]*y[i] is a task (n independent tasks)
 *   Communication: only one final sum reduction is needed
 *   Agglomeration: n/p contiguous elements per thread (schedule static)
 *   Mapping      : 1 block <-> 1 OpenMP thread
 *
 * Ways of organising the reduction (--variant):
 *   reduction  : OpenMP reduction(+:s) clause (standard)
 *   critical   : per-thread local sum + add to a shared variable inside #pragma omp critical
 *   atomic     : per-thread local sum + #pragma omp atomic
 *   falseshare : array partial[tid] updated INSIDE the loop (false sharing)
 *   padded     : like falseshare but each slot padded to one cache line (64 B)
 */
#include "common.h"
#include <omp.h>

#define PAD 8 /* 8 double = 64 byte = 1 cache line */

static double dot_reduction(const double *x, const double *y, long long n)
{
    double s = 0.0;
#pragma omp parallel for reduction(+:s) schedule(static)
    for (long long i = 0; i < n; ++i) s += x[i] * y[i];
    return s;
}

static double dot_critical(const double *x, const double *y, long long n)
{
    double s = 0.0;
#pragma omp parallel
    {
        double loc = 0.0;
#pragma omp for schedule(static) nowait
        for (long long i = 0; i < n; ++i) loc += x[i] * y[i];
#pragma omp critical
        s += loc;
    }
    return s;
}

static double dot_atomic(const double *x, const double *y, long long n)
{
    double s = 0.0;
#pragma omp parallel
    {
        double loc = 0.0;
#pragma omp for schedule(static) nowait
        for (long long i = 0; i < n; ++i) loc += x[i] * y[i];
#pragma omp atomic
        s += loc;
    }
    return s;
}

static double dot_partial(const double *x, const double *y, long long n, int stride)
{
    int p = omp_get_max_threads();
    volatile double *partial = (volatile double *)calloc((size_t)p * stride, sizeof(double));
#pragma omp parallel
    {
        int tid = omp_get_thread_num();
        partial[tid * stride] = 0.0;
#pragma omp for schedule(static)
        for (long long i = 0; i < n; ++i) partial[tid * stride] += x[i] * y[i];
    }
    double s = 0.0;
    for (int t = 0; t < p; ++t) s += partial[t * stride];
    free((void *)partial);
    return s;
}

int main(int argc, char **argv)
{
    Config cfg;
    if (cfg_parse(&cfg, argc, argv)) return 1;
    if (strcmp(cfg.variant, "default") == 0) cfg.variant = "reduction";
    omp_set_num_threads(cfg.p);
    long long n = cfg.n;

    double t0 = wtime();
    double *x = (double *)xmalloc((size_t)n * sizeof(double));
    double *y = (double *)xmalloc((size_t)n * sizeof(double));
    /* parallel initialisation: "first touch" places pages near the thread that uses them */
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < n; ++i) { x[i] = dot_x(cfg.seed, i); y[i] = dot_y(cfg.seed, i); }
    double t1 = wtime();

    double s = 0.0;
    volatile double sink = 0.0;
    double t2 = wtime();
    for (int r = 0; r < cfg.inner; ++r) {
        if (strcmp(cfg.variant, "reduction") == 0) s = dot_reduction(x, y, n);
        else if (strcmp(cfg.variant, "critical") == 0) s = dot_critical(x, y, n);
        else if (strcmp(cfg.variant, "atomic") == 0) s = dot_atomic(x, y, n);
        else if (strcmp(cfg.variant, "falseshare") == 0) s = dot_partial(x, y, n, 1);
        else if (strcmp(cfg.variant, "padded") == 0) s = dot_partial(x, y, n, PAD);
        else { fprintf(stderr, "invalid variant: %s\n", cfg.variant); return 1; }
        sink += s;
    }
    double t3 = wtime();
    (void)sink;

    double ref = kahan_dot(x, y, n);

    Result res = {0};
    res.problem = "dot"; res.impl = "omp"; res.method = "dot"; res.variant = cfg.variant; res.stop = "-";
    res.n = n; res.p = cfg.p; res.run = cfg.run; res.iters = cfg.inner; res.converged = 1;
    res.t_init = t1 - t0;
    res.t_compute = (t3 - t2) / cfg.inner;
    res.t_total = res.t_init + res.t_compute;
    res.err = fabs(s - ref) / fabs(ref);
    res.resid = s;
    if (!cfg.quiet) result_print(&res);
    result_csv(&res, cfg.csv);

    free(x); free(y);
    return 0;
}
