/*
 * linsys_mpi.c - Parallel Jacobi / block Gauss-Seidel with MPI
 *
 * PCAM:
 *   Partition    : each row i of A (computing x_i) is a task
 *   Communication: in every iteration EVERY task needs ALL of x^k (dense matrix)
 *                  -> gather the vector (all-gather) after each iteration
 *                  + a global reduction (max |dx| / sum r^2) for the convergence test
 *   Agglomeration: partition into contiguous ROW BLOCKS (n/p rows per rank)
 *                  -> each rank holds A_loc (n/p x n), b_loc and a full copy of x
 *   Mapping      : 1 row block <-> 1 MPI process
 *
 * --dist gen      : each rank generates its own rows (initialisation is parallel too)
 * --dist scatter  : rank 0 generates all of A, b then MPI_Scatterv by rows (simulates reading a file)
 *
 * --variant allgather : gather x with MPI_Allgatherv
 * --variant gatherbc  : MPI_Gatherv to rank 0 + MPI_Bcast (two steps, for comparison)
 * --check K           : MPI_Allreduce convergence test every K iterations (less synchronisation)
 *
 * --method gs : Gauss-Seidel inside a rank's block, Jacobi across ranks (block-GS / hybrid)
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
    if (strcmp(cfg.variant, "default") == 0) cfg.variant = "allgather";
    const int is_gs = strcmp(cfg.method, "gs") == 0;
    const int stop_resid = strcmp(cfg.stop, "resid") == 0;
    const int use_allgather = strcmp(cfg.variant, "allgather") == 0;
    if (!use_allgather && strcmp(cfg.variant, "gatherbc") != 0) {
        if (rank == 0) fprintf(stderr, "invalid variant: %s\n", cfg.variant);
        MPI_Finalize(); return 1;
    }
    const long long n = cfg.n;

    /* ------------- row partition ------------- */
    int *counts = (int *)xmalloc(size * sizeof(int));
    int *displs = (int *)xmalloc(size * sizeof(int));
    {
        long long base = n / size, rem = n % size;
        for (int r = 0; r < size; ++r) {
            counts[r] = (int)(base + (r < rem ? 1 : 0));
            displs[r] = (int)(r * base + (r < rem ? r : rem));
        }
    }
    const long long nloc = counts[rank], lo = displs[rank];

    /* ------------- initialisation ------------- */
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    double *Aloc = (double *)xmalloc((size_t)nloc * n * sizeof(double));
    double *bloc = (double *)xmalloc((size_t)nloc * sizeof(double));
    double *xt   = (double *)xmalloc((size_t)n * sizeof(double));
    double *x    = (double *)calloc((size_t)n, sizeof(double));
    double *xnew = (double *)calloc((size_t)nloc + 1, sizeof(double)); /* this rank's new part */
    gen_xtrue(cfg.seed, n, xt);
    double t_dist = 0.0;
    if (strcmp(cfg.dist, "scatter") == 0) {
        double *A = NULL, *b = NULL;
        int *rc = NULL, *rd = NULL;
        if (rank == 0) {
            A = (double *)xmalloc((size_t)n * n * sizeof(double));
            b = (double *)xmalloc((size_t)n * sizeof(double));
            for (long long i = 0; i < n; ++i) b[i] = gen_row(cfg.seed, i, n, cfg.alpha, xt, A + i * n);
            rc = (int *)xmalloc(size * sizeof(int));
            rd = (int *)xmalloc(size * sizeof(int));
        }
        /* send whole rows: a "row" datatype avoids int overflow when n*n is large */
        MPI_Datatype row_t;
        MPI_Type_contiguous((int)n, MPI_DOUBLE, &row_t);
        MPI_Type_commit(&row_t);
        double ts = MPI_Wtime();
        MPI_Scatterv(A, counts, displs, row_t, Aloc, (int)nloc, row_t, 0, MPI_COMM_WORLD);
        MPI_Scatterv(b, counts, displs, MPI_DOUBLE, bloc, (int)nloc, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        t_dist = MPI_Wtime() - ts;
        MPI_Type_free(&row_t);
        free(A); free(b); free(rc); free(rd);
    } else {
        for (long long i = 0; i < nloc; ++i)
            bloc[i] = gen_row(cfg.seed, lo + i, n, cfg.alpha, xt, Aloc + i * n);
    }
    double bn_loc = 0.0, bnorm = 0.0;
    for (long long i = 0; i < nloc; ++i) bn_loc += bloc[i] * bloc[i];
    MPI_Allreduce(&bn_loc, &bnorm, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    bnorm = sqrt(bnorm);
    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    /* ------------- iteration ------------- */
    double t_comm = 0.0, t_comp = 0.0;
    int it = 0, conv = 0;
    while (it < cfg.maxit && !conv) {
        double a = MPI_Wtime();
        double diff = 0.0, r2 = 0.0;
        for (long long ii = 0; ii < nloc; ++ii) {
            const long long i = lo + ii;
            const double *Ai = Aloc + ii * n;
            double s = 0.0;
            if (!is_gs) {
                for (long long j = 0; j < n; ++j) s += Ai[j] * x[j];
            } else {
                for (long long j = 0; j < lo; ++j) s += Ai[j] * x[j];
                for (long long j = lo; j < i; ++j) s += Ai[j] * xnew[j - lo];
                for (long long j = i; j < n; ++j) s += Ai[j] * x[j];
            }
            double r = bloc[ii] - s, d = r / Ai[i];
            xnew[ii] = x[i] + d;
            r2 += r * r;
            if (fabs(d) > diff) diff = fabs(d);
        }
        double c = MPI_Wtime();
        /* gather the solution vector */
        if (use_allgather) {
            MPI_Allgatherv(xnew, (int)nloc, MPI_DOUBLE, x, counts, displs, MPI_DOUBLE, MPI_COMM_WORLD);
        } else {
            MPI_Gatherv(xnew, (int)nloc, MPI_DOUBLE, x, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            MPI_Bcast(x, (int)n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        }
        ++it;
        if (it % cfg.check == 0) {
            double loc = stop_resid ? r2 : diff, glob;
            MPI_Allreduce(&loc, &glob, 1, MPI_DOUBLE, stop_resid ? MPI_SUM : MPI_MAX, MPI_COMM_WORLD);
            conv = stop_resid ? (sqrt(glob) / bnorm < cfg.tol) : (glob < cfg.tol);
        }
        double e = MPI_Wtime();
        t_comp += c - a;
        t_comm += e - c;
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double t2 = MPI_Wtime();

    /* ------------- verification (not timed) ------------- */
    double loc2[2] = {0.0, 0.0}, glob2[2];
    double err_loc = 0.0, err = 0.0;
    for (long long ii = 0; ii < nloc; ++ii) {
        const double *Ai = Aloc + ii * n;
        double s = 0.0;
        for (long long j = 0; j < n; ++j) s += Ai[j] * x[j];
        loc2[0] += (bloc[ii] - s) * (bloc[ii] - s);
        double ee = fabs(x[lo + ii] - xt[lo + ii]);
        if (ee > err_loc) err_loc = ee;
    }
    MPI_Reduce(loc2, glob2, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&err_loc, &err, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    double tl[3] = { t_comp, t_comm, t_dist }, tm[3];
    MPI_Reduce(tl, tm, 3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        char variant[64];
        snprintf(variant, sizeof variant, "%s-%s-k%d", cfg.variant, cfg.dist, cfg.check);
        Result res = {0};
        res.problem = "linsys"; res.impl = "mpi"; res.method = cfg.method; res.variant = variant; res.stop = cfg.stop;
        res.n = n; res.p = size; res.run = cfg.run; res.iters = it; res.converged = conv;
        res.t_init = t1 - t0;
        res.t_compute = tm[0];
        res.t_comm = tm[1];
        res.t_total = t2 - t0;
        res.err = err;
        res.resid = sqrt(glob2[0]) / bnorm;
        if (!cfg.quiet) result_print(&res);
        result_csv(&res, cfg.csv);
    }
    free(Aloc); free(bloc); free(xt); free(x); free(xnew); free(counts); free(displs);
    MPI_Finalize();
    return 0;
}
