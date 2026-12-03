/*
 * dot_mpi.c - Parallel dot product with MPI (distributed memory)
 *
 * PCAM:
 *   Partition    : n products x[i]*y[i]
 *   Communication: one global reduction (log2 p tree steps inside MPI)
 *   Agglomeration: contiguous blocks of ~n/p elements per process
 *   Mapping      : 1 block <-> 1 MPI process (rank)
 *
 * --dist gen     : each rank generates its own part (no communication)
 * --dist scatter : rank 0 generates everything then MPI_Scatterv (simulates reading from one source)
 * --variant reduce    : MPI_Reduce to rank 0
 * --variant allreduce : MPI_Allreduce (every rank gets the result)
 *
 * Reported times = MAX over ranks (the slowest rank decides).
 */
#include <mpi.h>
#include "common.h"

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    Config cfg;
    if (cfg_parse(&cfg, argc, argv)) { MPI_Finalize(); return 1; }
    if (strcmp(cfg.variant, "default") == 0) cfg.variant = "allreduce";
    int use_all = strcmp(cfg.variant, "allreduce") == 0;
    long long n = cfg.n;

    /* block partition: rank r owns [lo, lo+cnt) */
    long long base = n / size, rem = n % size;
    long long cnt = base + (rank < rem ? 1 : 0);
    long long lo = rank * base + (rank < rem ? rank : rem);

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    double *x = (double *)xmalloc((size_t)cnt * sizeof(double));
    double *y = (double *)xmalloc((size_t)cnt * sizeof(double));
    double t_scatter = 0.0;
    if (strcmp(cfg.dist, "scatter") == 0) {
        int *counts = NULL, *displs = NULL;
        double *X = NULL, *Y = NULL;
        if (rank == 0) {
            X = (double *)xmalloc((size_t)n * sizeof(double));
            Y = (double *)xmalloc((size_t)n * sizeof(double));
            for (long long i = 0; i < n; ++i) { X[i] = dot_x(cfg.seed, i); Y[i] = dot_y(cfg.seed, i); }
            counts = (int *)xmalloc(size * sizeof(int));
            displs = (int *)xmalloc(size * sizeof(int));
            for (int r = 0; r < size; ++r) {
                counts[r] = (int)(base + (r < rem ? 1 : 0));
                displs[r] = (int)(r * base + (r < rem ? r : rem));
            }
        }
        double ts = MPI_Wtime();
        MPI_Scatterv(X, counts, displs, MPI_DOUBLE, x, (int)cnt, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(Y, counts, displs, MPI_DOUBLE, y, (int)cnt, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        t_scatter = MPI_Wtime() - ts;
        free(X); free(Y); free(counts); free(displs);
    } else {
        for (long long i = 0; i < cnt; ++i) { x[i] = dot_x(cfg.seed, lo + i); y[i] = dot_y(cfg.seed, lo + i); }
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    double s = 0.0, tcomp = 0.0, tcomm = 0.0;
    volatile double sink = 0.0;
    for (int r = 0; r < cfg.inner; ++r) {
        double a = MPI_Wtime();
        double loc = 0.0;
        for (long long i = 0; i < cnt; ++i) loc += x[i] * y[i];
        double b = MPI_Wtime();
        if (use_all) MPI_Allreduce(&loc, &s, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        else MPI_Reduce(&loc, &s, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        double c = MPI_Wtime();
        tcomp += b - a; tcomm += c - b;
        sink += s;
    }
    (void)sink;

    /* reference: Kahan sum per block, then summed */
    double ref_loc = kahan_dot(x, y, cnt), ref = 0.0;
    MPI_Reduce(&ref_loc, &ref, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    double loc_t[4] = { t1 - t0, tcomp / cfg.inner, tcomm / cfg.inner, t_scatter }, max_t[4];
    MPI_Reduce(loc_t, max_t, 4, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        char variant[64];
        snprintf(variant, sizeof variant, "%s-%s", cfg.variant, cfg.dist);
        Result res = {0};
        res.problem = "dot"; res.impl = "mpi"; res.method = "dot"; res.variant = variant; res.stop = "-";
        res.n = n; res.p = size; res.run = cfg.run; res.iters = cfg.inner; res.converged = 1;
        res.t_init = max_t[0];
        res.t_compute = max_t[1];
        res.t_comm = max_t[2];
        res.t_total = res.t_init + res.t_compute + res.t_comm;
        res.err = fabs(s - ref) / fabs(ref);
        res.resid = s;
        if (!cfg.quiet) result_print(&res);
        result_csv(&res, cfg.csv);
    }
    free(x); free(y);
    MPI_Finalize();
    return 0;
}
