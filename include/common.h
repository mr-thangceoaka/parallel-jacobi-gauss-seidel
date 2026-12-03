/*
 * common.h - Shared utilities for all versions (seq / OpenMP / MPI / CUDA)
 *   - High-resolution wall-clock timer
 *   - DETERMINISTIC pseudo-random generator indexed by (i, j): every version and
 *     every partitioning produces the SAME data -> fair comparison.
 *   - Generator for a diagonally dominant system A x = b (Jacobi / Gauss-Seidel converge)
 *   - Command-line parsing, CSV result output
 *
 * Header-only, C99 and C++ compatible (nvcc/MSVC).
 */
#ifndef TTSS_COMMON_H
#define TTSS_COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

/* ------------------------------------------------------------------ */
/* Timer                                                               */
/* ------------------------------------------------------------------ */
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
static inline double wtime(void)
{
    static LARGE_INTEGER freq;
    static int init = 0;
    LARGE_INTEGER c;
    if (!init) { QueryPerformanceFrequency(&freq); init = 1; }
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)freq.QuadPart;
}
#else
#include <time.h>
static inline double wtime(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}
#endif

/* ------------------------------------------------------------------ */
/* Deterministic random numbers: value depends only on (seed, i, j)    */
/* ------------------------------------------------------------------ */
static inline uint64_t splitmix64(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/* uniform double in [0, 1) */
static inline double hash_u01(uint64_t seed, uint64_t i, uint64_t j)
{
    uint64_t h = splitmix64(splitmix64(seed + i) + j);
    return (double)(h >> 11) * (1.0 / 9007199254740992.0);
}

/* ------------------------------------------------------------------ */
/* Common task: dot product                                            */
/* ------------------------------------------------------------------ */
static inline double dot_x(uint64_t seed, int64_t i) { return hash_u01(seed, 1, (uint64_t)i); }
static inline double dot_y(uint64_t seed, int64_t i) { return hash_u01(seed, 2, (uint64_t)i) - 0.5; }

/* Kahan-compensated dot product - used as the reference value */
static inline double kahan_dot(const double *x, const double *y, long long n)
{
    double s = 0.0, c = 0.0;
    for (long long i = 0; i < n; ++i) {
        double t = x[i] * y[i] - c;
        double u = s + t;
        c = (u - s) - t;
        s = u;
    }
    return s;
}

/* ------------------------------------------------------------------ */
/* Group task: linear system A x = b                                    */
/*   A[i][j] ~ U[0,1)  (j != i)                                         */
/*   A[i][i] = alpha * sum_{j!=i} A[i][j]   (alpha > 1: diag. dominant)  */
/*   x*_j    = 1 + U[0,1)   (known exact solution -> true error)         */
/*   b       = A x*                                                     */
/* Every row of D^-1 R sums to 1/alpha and R >= 0, so the spectral      */
/* radius of the Jacobi iteration matrix is exactly 1/alpha             */
/* -> the number of iterations is controllable.                         */
/* ------------------------------------------------------------------ */
static inline double xtrue_val(uint64_t seed, int64_t j) { return 1.0 + hash_u01(seed, 0xABCDEFULL, (uint64_t)j); }

static inline void gen_xtrue(uint64_t seed, int64_t n, double *xt)
{
    for (int64_t j = 0; j < n; ++j) xt[j] = xtrue_val(seed, j);
}

/* Generate row i of A into row[0..n-1] and return b_i. Needs xt (exact solution). */
static inline double gen_row(uint64_t seed, int64_t i, int64_t n, double alpha,
                             const double *xt, double *row)
{
    double s = 0.0, b = 0.0;
    uint64_t base = splitmix64(seed + 0x1000ULL + (uint64_t)i);
    for (int64_t j = 0; j < n; ++j) {
        if (j == i) { row[j] = 0.0; continue; }
        uint64_t h = splitmix64(base + (uint64_t)j);
        double v = (double)(h >> 11) * (1.0 / 9007199254740992.0);
        row[j] = v;
        s += v;
        b += v * xt[j];
    }
    if (s == 0.0) s = 1.0; /* n == 1 */
    row[i] = alpha * s;
    b += row[i] * xt[i];
    return b;
}

/* ------------------------------------------------------------------ */
/* Command-line options                                                */
/* ------------------------------------------------------------------ */
typedef struct {
    long long n;          /* problem size                                  */
    int p;                /* number of threads (OpenMP)                    */
    int run;              /* run index (written to CSV)                    */
    int maxit;            /* maximum number of iterations                  */
    int check;            /* test convergence every `check` iterations     */
    int inner;            /* (dot) repeat the kernel R times for timing    */
    double alpha;         /* diagonal dominance factor                     */
    double tol;           /* stopping tolerance                            */
    uint64_t seed;
    const char *method;   /* jacobi | gs                                   */
    const char *variant;  /* implementation variant                        */
    const char *stop;     /* diff | resid                                  */
    const char *csv;      /* result CSV file (NULL: do not write)          */
    const char *dist;     /* (MPI) gen | scatter                           */
    int quiet;
} Config;

static inline void cfg_default(Config *c)
{
    c->n = 1000; c->p = 1; c->run = 0; c->maxit = 10000; c->check = 1; c->inner = 10;
    c->alpha = 1.2; c->tol = 1e-8; c->seed = 2026;
    c->method = "jacobi"; c->variant = "default"; c->stop = "diff";
    c->csv = NULL; c->dist = "gen"; c->quiet = 0;
}

static inline void cfg_usage(const char *prog)
{
    fprintf(stderr,
        "Usage: %s [--n N] [--p threads] [--method jacobi|gs] [--variant V]\n"
        "          [--stop diff|resid] [--tol T] [--maxit M] [--check K]\n"
        "          [--alpha A] [--seed S] [--inner R] [--dist gen|scatter]\n"
        "          [--run r] [--csv file.csv] [--quiet]\n", prog);
}

static inline int cfg_parse(Config *c, int argc, char **argv)
{
    cfg_default(c);
    for (int i = 1; i < argc; ++i) {
        const char *k = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
#define TAKE(name) (strcmp(k, name) == 0 && v && (++i, 1))
        if (strcmp(k, "--quiet") == 0) c->quiet = 1;
        else if (strcmp(k, "-h") == 0 || strcmp(k, "--help") == 0) { cfg_usage(argv[0]); return -1; }
        else if (TAKE("--n")) c->n = atoll(v);
        else if (TAKE("--p")) c->p = atoi(v);
        else if (TAKE("--run")) c->run = atoi(v);
        else if (TAKE("--maxit")) c->maxit = atoi(v);
        else if (TAKE("--check")) c->check = atoi(v);
        else if (TAKE("--inner")) c->inner = atoi(v);
        else if (TAKE("--alpha")) c->alpha = atof(v);
        else if (TAKE("--tol")) c->tol = atof(v);
        else if (TAKE("--seed")) c->seed = (uint64_t)atoll(v);
        else if (TAKE("--method")) c->method = v;
        else if (TAKE("--variant")) c->variant = v;
        else if (TAKE("--stop")) c->stop = v;
        else if (TAKE("--csv")) c->csv = v;
        else if (TAKE("--dist")) c->dist = v;
        else { fprintf(stderr, "Invalid option: %s\n", k); cfg_usage(argv[0]); return -1; }
#undef TAKE
    }
    if (c->check < 1) c->check = 1;
    if (c->inner < 1) c->inner = 1;
    if (c->p < 1) c->p = 1;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Results                                                             */
/* ------------------------------------------------------------------ */
typedef struct {
    const char *problem;  /* dot | linsys        */
    const char *impl;     /* seq | omp | mpi | cuda */
    const char *method;
    const char *variant;
    const char *stop;
    long long n;
    int p;
    int run;
    int iters;
    int converged;
    double t_init;        /* data generation / allocation / distribution */
    double t_compute;     /* iteration loop (excluding t_comm)        */
    double t_comm;        /* MPI: communication; CUDA: H2D + D2H      */
    double t_total;       /* total time (init + solve)               */
    double err;           /* linsys: ||x - x*||_inf ; dot: relative error */
    double resid;         /* linsys: ||b - A x||_2 / ||b||_2 ; dot: value  */
} Result;

#define CSV_HEADER "problem,impl,method,variant,stop,n,p,run,iters,converged,t_init,t_compute,t_comm,t_total,err,resid\n"

static inline void result_print(const Result *r)
{
    printf("[%s/%s] method=%s variant=%s stop=%s n=%lld p=%d run=%d iters=%d conv=%d "
           "t_init=%.6f t_compute=%.6f t_comm=%.6f t_total=%.6f err=%.3e resid=%.3e\n",
           r->problem, r->impl, r->method, r->variant, r->stop, r->n, r->p, r->run,
           r->iters, r->converged, r->t_init, r->t_compute, r->t_comm, r->t_total,
           r->err, r->resid);
}

static inline void result_csv(const Result *r, const char *path)
{
    if (!path) return;
    FILE *f = fopen(path, "a+");
    if (!f) { perror(path); return; }
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0) fputs(CSV_HEADER, f);
    fprintf(f, "%s,%s,%s,%s,%s,%lld,%d,%d,%d,%d,%.9f,%.9f,%.9f,%.9f,%.6e,%.6e\n",
            r->problem, r->impl, r->method, r->variant, r->stop, r->n, r->p, r->run,
            r->iters, r->converged, r->t_init, r->t_compute, r->t_comm, r->t_total,
            r->err, r->resid);
    fclose(f);
}

static inline void *xmalloc(size_t bytes)
{
    void *p = malloc(bytes ? bytes : 1);
    if (!p) { fprintf(stderr, "Out of memory (%zu bytes)\n", bytes); exit(2); }
    return p;
}

#endif /* TTSS_COMMON_H */
