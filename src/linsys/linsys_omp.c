/*
 * linsys_omp.c - Parallel Jacobi / Gauss-Seidel with OpenMP
 *
 * PCAM (Jacobi):
 *   Partition    : each row i (computing x_i^{k+1}) is a task; n independent tasks per iteration
 *   Communication: every task reads ALL of x^k (shared memory -> only a barrier between iterations)
 *                  + one reduction (max |dx| or sum r^2) for the convergence test
 *   Agglomeration: blocks of n/p contiguous rows per thread (schedule static) -> streaming access to A
 *   Mapping      : 1 row block <-> 1 thread
 *
 * --method jacobi --variant:
 *   forred  : one "#pragma omp parallel for reduction(...)" per iteration (fork/join every iteration)
 *   persist : a single parallel region, "omp for reduction" inside, "omp single" for the test
 *   crit    : a single parallel region, per-thread max/sum combined with "omp critical"
 *   (With --check K: reduction + test only every K iterations -> less synchronisation)
 *
 * --method gs --variant:
 *   rowdot  : EXACT Gauss-Seidel; parallelise the dot product of each row
 *             (n synchronisation points per sweep -> very high synchronisation cost)
 *   block   : block Gauss-Seidel (hybrid with Jacobi): inside its own block a thread uses the
 *             newest values (GS), across blocks the previous sweep (Jacobi). Deterministic, 2 vectors.
 */
#include "common.h"
#include <omp.h>

typedef struct {
    long long n;
    double *A, *b, *xt, *x, *xn;
    double bnorm;
} System;

static void sys_init(System *S, const Config *cfg)
{
    long long n = cfg->n;
    S->n = n;
    S->A  = (double *)xmalloc((size_t)n * n * sizeof(double));
    S->b  = (double *)xmalloc((size_t)n * sizeof(double));
    S->xt = (double *)xmalloc((size_t)n * sizeof(double));
    S->x  = (double *)xmalloc((size_t)n * sizeof(double));
    S->xn = (double *)xmalloc((size_t)n * sizeof(double));
    double bn = 0.0;
#pragma omp parallel
    {
#pragma omp for schedule(static)
        for (long long j = 0; j < n; ++j) { S->xt[j] = xtrue_val(cfg->seed, j); S->x[j] = 0.0; S->xn[j] = 0.0; }
        /* first-touch: the thread that processes row i also initialises row i */
#pragma omp for schedule(static) reduction(+:bn)
        for (long long i = 0; i < n; ++i) {
            S->b[i] = gen_row(cfg->seed, i, n, cfg->alpha, S->xt, S->A + i * n);
            bn += S->b[i] * S->b[i];
        }
    }
    S->bnorm = sqrt(bn);
}

/* ------------------------------------------------------------------ */
/* Jacobi                                                              */
/* ------------------------------------------------------------------ */
static int jacobi_forred(System *S, const Config *cfg, int stop_resid, int *conv)
{
    const long long n = S->n;
    double *A = S->A, *b = S->b, *x = S->x, *xn = S->xn;
    int it = 0;
    *conv = 0;
    while (it < cfg->maxit && !*conv) {
        double diff = 0.0, r2 = 0.0;
#pragma omp parallel for schedule(static) reduction(max:diff) reduction(+:r2)
        for (long long i = 0; i < n; ++i) {
            const double *Ai = A + i * n;
            double s = 0.0;
            for (long long j = 0; j < n; ++j) s += Ai[j] * x[j];
            double r = b[i] - s, d = r / Ai[i];
            xn[i] = x[i] + d;
            r2 += r * r;
            if (fabs(d) > diff) diff = fabs(d);
        }
        double *t = x; x = xn; xn = t;
        ++it;
        if (it % cfg->check == 0)
            *conv = stop_resid ? (sqrt(r2) / S->bnorm < cfg->tol) : (diff < cfg->tol);
    }
    S->x = x; S->xn = xn;
    return it;
}

static int jacobi_persist(System *S, const Config *cfg, int stop_resid, int use_critical, int *conv)
{
    const long long n = S->n;
    double *A = S->A, *b = S->b;
    double *x = S->x, *xn = S->xn;   /* shared, only swapped inside omp single */
    int it = 0, done = 0;
    double diff = 0.0, r2 = 0.0;     /* shared reduction targets */

#pragma omp parallel
    {
        while (!done) {
            int need = ((it + 1) % cfg->check == 0); /* test convergence in this iteration? */
            double ldiff = 0.0, lr2 = 0.0;
            if (use_critical || !need) {
#pragma omp for schedule(static)
                for (long long i = 0; i < n; ++i) {
                    const double *Ai = A + i * n;
                    double s = 0.0;
                    for (long long j = 0; j < n; ++j) s += Ai[j] * x[j];
                    double r = b[i] - s, d = r / Ai[i];
                    xn[i] = x[i] + d;
                    lr2 += r * r;
                    if (fabs(d) > ldiff) ldiff = fabs(d);
                }
                /* implicit barrier at the end of omp for */
                if (need) {
#pragma omp critical
                    {
                        if (ldiff > diff) diff = ldiff;
                        r2 += lr2;
                    }
                }
            } else {
#pragma omp for schedule(static) reduction(max:diff) reduction(+:r2)
                for (long long i = 0; i < n; ++i) {
                    const double *Ai = A + i * n;
                    double s = 0.0;
                    for (long long j = 0; j < n; ++j) s += Ai[j] * x[j];
                    double r = b[i] - s, d = r / Ai[i];
                    xn[i] = x[i] + d;
                    r2 += r * r;
                    if (fabs(d) > diff) diff = fabs(d);
                }
            }
#pragma omp barrier
#pragma omp single
            {
                double *t = x; x = xn; xn = t;
                ++it;
                if (need) {
                    int c = stop_resid ? (sqrt(r2) / S->bnorm < cfg->tol) : (diff < cfg->tol);
                    if (c) { *conv = 1; done = 1; }
                    diff = 0.0; r2 = 0.0;
                }
                if (it >= cfg->maxit) done = 1;
            } /* implicit barrier of single: all threads see the new x, xn, done */
        }
    }
    S->x = x; S->xn = xn;
    return it;
}

/* ------------------------------------------------------------------ */
/* Gauss-Seidel                                                        */
/* ------------------------------------------------------------------ */
static int gs_rowdot(System *S, const Config *cfg, int stop_resid, int *conv)
{
    const long long n = S->n;
    double *A = S->A, *b = S->b, *x = S->x;
    int it = 0, done = 0;
    double s = 0.0, diff = 0.0, r2 = 0.0;
#pragma omp parallel
    {
        while (!done) {
            for (long long i = 0; i < n; ++i) {
                const double *Ai = A + i * n;
#pragma omp for schedule(static) reduction(+:s)
                for (long long j = 0; j < n; ++j) s += Ai[j] * x[j];
                /* implicit barrier -> s is fully reduced */
#pragma omp single
                {
                    double r = b[i] - s, d = r / Ai[i];
                    x[i] += d;
                    r2 += r * r;
                    if (fabs(d) > diff) diff = fabs(d);
                    s = 0.0;
                } /* implicit barrier -> all threads see the new x[i] */
            }
#pragma omp single
            {
                ++it;
                if (it % cfg->check == 0) {
                    int c = stop_resid ? (sqrt(r2) / S->bnorm < cfg->tol) : (diff < cfg->tol);
                    if (c) { *conv = 1; done = 1; }
                }
                diff = 0.0; r2 = 0.0;
                if (it >= cfg->maxit) done = 1;
            }
        }
    }
    return it;
}

static int gs_block(System *S, const Config *cfg, int stop_resid, int *conv)
{
    const long long n = S->n;
    double *A = S->A, *b = S->b;
    double *x = S->x, *xn = S->xn;
    int it = 0, done = 0;
    double diff = 0.0, r2 = 0.0;
#pragma omp parallel
    {
        int p = omp_get_num_threads(), t = omp_get_thread_num();
        long long base = n / p, rem = n % p;
        long long lo = t * base + (t < rem ? t : rem);
        long long hi = lo + base + (t < rem ? 1 : 0);
        while (!done) {
            double ldiff = 0.0, lr2 = 0.0;
            for (long long i = lo; i < hi; ++i) {
                const double *Ai = A + i * n;
                double s = 0.0;
                for (long long j = 0; j < lo; ++j) s += Ai[j] * x[j];   /* other blocks: old values */
                for (long long j = lo; j < i; ++j) s += Ai[j] * xn[j];  /* own block: new values */
                for (long long j = i; j < n; ++j) s += Ai[j] * x[j];    /* remainder: old values */
                double r = b[i] - s, d = r / Ai[i];
                xn[i] = x[i] + d;
                lr2 += r * r;
                if (fabs(d) > ldiff) ldiff = fabs(d);
            }
#pragma omp critical
            {
                if (ldiff > diff) diff = ldiff;
                r2 += lr2;
            }
#pragma omp barrier
#pragma omp single
            {
                double *tmp = x; x = xn; xn = tmp;
                ++it;
                if (it % cfg->check == 0) {
                    int c = stop_resid ? (sqrt(r2) / S->bnorm < cfg->tol) : (diff < cfg->tol);
                    if (c) { *conv = 1; done = 1; }
                }
                diff = 0.0; r2 = 0.0;
                if (it >= cfg->maxit) done = 1;
            }
        }
    }
    S->x = x; S->xn = xn;
    return it;
}

int main(int argc, char **argv)
{
    Config cfg;
    if (cfg_parse(&cfg, argc, argv)) return 1;
    omp_set_num_threads(cfg.p);
    const int is_gs = strcmp(cfg.method, "gs") == 0;
    const int stop_resid = strcmp(cfg.stop, "resid") == 0;
    if (strcmp(cfg.variant, "default") == 0) cfg.variant = is_gs ? "block" : "persist";

    double t0 = wtime();
    System S;
    sys_init(&S, &cfg);
    double t1 = wtime();

    int conv = 0, it;
    if (!is_gs && strcmp(cfg.variant, "forred") == 0) it = jacobi_forred(&S, &cfg, stop_resid, &conv);
    else if (!is_gs && strcmp(cfg.variant, "persist") == 0) it = jacobi_persist(&S, &cfg, stop_resid, 0, &conv);
    else if (!is_gs && strcmp(cfg.variant, "crit") == 0) it = jacobi_persist(&S, &cfg, stop_resid, 1, &conv);
    else if (is_gs && strcmp(cfg.variant, "rowdot") == 0) it = gs_rowdot(&S, &cfg, stop_resid, &conv);
    else if (is_gs && strcmp(cfg.variant, "block") == 0) it = gs_block(&S, &cfg, stop_resid, &conv);
    else { fprintf(stderr, "method/invalid variant: %s/%s\n", cfg.method, cfg.variant); return 1; }
    double t2 = wtime();

    /* verification (not timed) */
    const long long n = S.n;
    double err = 0.0, rr = 0.0;
#pragma omp parallel for reduction(max:err) reduction(+:rr)
    for (long long i = 0; i < n; ++i) {
        const double *Ai = S.A + i * n;
        double s = 0.0;
        for (long long j = 0; j < n; ++j) s += Ai[j] * S.x[j];
        rr += (S.b[i] - s) * (S.b[i] - s);
        double e = fabs(S.x[i] - S.xt[i]);
        if (e > err) err = e;
    }

    char variant[64];
    snprintf(variant, sizeof variant, "%s-k%d", cfg.variant, cfg.check);
    Result res = {0};
    res.problem = "linsys"; res.impl = "omp"; res.method = cfg.method; res.variant = variant; res.stop = cfg.stop;
    res.n = n; res.p = cfg.p; res.run = cfg.run; res.iters = it; res.converged = conv;
    res.t_init = t1 - t0;
    res.t_compute = t2 - t1;
    res.t_total = t2 - t0;
    res.err = err;
    res.resid = sqrt(rr) / S.bnorm;
    if (!cfg.quiet) result_print(&res);
    result_csv(&res, cfg.csv);

    free(S.A); free(S.b); free(S.xt); free(S.x); free(S.xn);
    return 0;
}
