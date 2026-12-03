/*
 * linsys_seq.c - Solve A x = b with Jacobi / Gauss-Seidel iteration (sequential)
 *
 * Jacobi      : x_i^{k+1} = x_i^k + (b_i - sum_j A_ij x_j^k) / A_ii       (needs 2 vectors x, x_new)
 * Gauss-Seidel: x_i       = x_i   + (b_i - sum_j A_ij x_j)   / A_ii       (in-place update, 1 vector)
 *
 * Writing the update as "x + r_i / A_ii" removes the j != i branch from the inner loop
 * and gives the residual r_i = b_i - (A x^k)_i of the old vector for free (Jacobi)
 * -> the residual stopping criterion needs no extra matrix-vector product.
 *
 * Stopping criterion (--stop):
 *   diff  : ||x^{k+1} - x^k||_inf < tol
 *   resid : ||b - A x^k||_2 / ||b||_2 < tol
 */
#include "common.h"

int main(int argc, char **argv)
{
    Config cfg;
    if (cfg_parse(&cfg, argc, argv)) return 1;
    const long long n = cfg.n;
    const int is_gs = strcmp(cfg.method, "gs") == 0;
    const int stop_resid = strcmp(cfg.stop, "resid") == 0;

    /* ---------------- initialisation ---------------- */
    double t0 = wtime();
    double *A  = (double *)xmalloc((size_t)n * n * sizeof(double));
    double *b  = (double *)xmalloc((size_t)n * sizeof(double));
    double *xt = (double *)xmalloc((size_t)n * sizeof(double));
    double *x  = (double *)calloc((size_t)n, sizeof(double));
    double *xn = (double *)calloc((size_t)n, sizeof(double));
    gen_xtrue(cfg.seed, n, xt);
    for (long long i = 0; i < n; ++i) b[i] = gen_row(cfg.seed, i, n, cfg.alpha, xt, A + i * n);
    double bnorm = 0.0;
    for (long long i = 0; i < n; ++i) bnorm += b[i] * b[i];
    bnorm = sqrt(bnorm);
    double t1 = wtime();

    /* ---------------- iteration ---------------- */
    int it = 0, conv = 0;
    for (it = 0; it < cfg.maxit && !conv;) {
        double diff = 0.0, r2 = 0.0;
        if (!is_gs) {
            for (long long i = 0; i < n; ++i) {
                const double *Ai = A + i * n;
                double s = 0.0;
                for (long long j = 0; j < n; ++j) s += Ai[j] * x[j];
                double r = b[i] - s;
                double d = r / Ai[i];
                xn[i] = x[i] + d;
                r2 += r * r;
                if (fabs(d) > diff) diff = fabs(d);
            }
            double *tmp = x; x = xn; xn = tmp;
        } else {
            for (long long i = 0; i < n; ++i) {
                const double *Ai = A + i * n;
                double s = 0.0;
                for (long long j = 0; j < n; ++j) s += Ai[j] * x[j];
                double r = b[i] - s;
                double d = r / Ai[i];
                x[i] += d;
                r2 += r * r;
                if (fabs(d) > diff) diff = fabs(d);
            }
        }
        ++it;
        if (it % cfg.check == 0)
            conv = stop_resid ? (sqrt(r2) / bnorm < cfg.tol) : (diff < cfg.tol);
    }
    double t2 = wtime();

    /* ---------------- verification (not timed) ---------------- */
    double err = 0.0, rr = 0.0;
    for (long long i = 0; i < n; ++i) {
        const double *Ai = A + i * n;
        double s = 0.0;
        for (long long j = 0; j < n; ++j) s += Ai[j] * x[j];
        rr += (b[i] - s) * (b[i] - s);
        if (fabs(x[i] - xt[i]) > err) err = fabs(x[i] - xt[i]);
    }

    Result res = {0};
    res.problem = "linsys"; res.impl = "seq"; res.method = cfg.method; res.variant = "seq"; res.stop = cfg.stop;
    res.n = n; res.p = 1; res.run = cfg.run; res.iters = it; res.converged = conv;
    res.t_init = t1 - t0;
    res.t_compute = t2 - t1;
    res.t_total = t2 - t0;
    res.err = err;
    res.resid = sqrt(rr) / bnorm;
    if (!cfg.quiet) result_print(&res);
    result_csv(&res, cfg.csv);

    free(A); free(b); free(xt); free(x); free(xn);
    return 0;
}
