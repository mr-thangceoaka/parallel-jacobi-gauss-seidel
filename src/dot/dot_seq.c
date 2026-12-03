/* dot_seq.c - Sequential dot product (reference / baseline) */
#include "common.h"

int main(int argc, char **argv)
{
    Config cfg;
    if (cfg_parse(&cfg, argc, argv)) return 1;
    long long n = cfg.n;

    double t0 = wtime();
    double *x = (double *)xmalloc((size_t)n * sizeof(double));
    double *y = (double *)xmalloc((size_t)n * sizeof(double));
    for (long long i = 0; i < n; ++i) { x[i] = dot_x(cfg.seed, i); y[i] = dot_y(cfg.seed, i); }
    double t1 = wtime();

    volatile double sink = 0.0;
    double s = 0.0;
    double t2 = wtime();
    for (int r = 0; r < cfg.inner; ++r) {
        s = 0.0;
        for (long long i = 0; i < n; ++i) s += x[i] * y[i];
        sink += s;
    }
    double t3 = wtime();
    (void)sink;

    double ref = kahan_dot(x, y, n);

    Result res = {0};
    res.problem = "dot"; res.impl = "seq"; res.method = "dot"; res.variant = "seq"; res.stop = "-";
    res.n = n; res.p = 1; res.run = cfg.run; res.iters = cfg.inner; res.converged = 1;
    res.t_init = t1 - t0;
    res.t_compute = (t3 - t2) / cfg.inner;
    res.t_comm = 0.0;
    res.t_total = res.t_init + res.t_compute;
    res.err = fabs(s - ref) / fabs(ref);
    res.resid = s;
    if (!cfg.quiet) result_print(&res);
    result_csv(&res, cfg.csv);

    free(x); free(y);
    return 0;
}
