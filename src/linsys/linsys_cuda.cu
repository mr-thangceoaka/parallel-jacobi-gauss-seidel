/*
 * linsys_cuda.cu - Jacobi iteration on the GPU (CUDA)
 *
 * PCAM:
 *   Partition    : each row i -> 1 task (computing x_i^{k+1})
 *   Communication: every task reads all of x^k from global memory; synchronisation between
 *                  iterations = kernel launch boundary; convergence reduction only when testing
 *   Agglomeration: --variant warp-*   : 1 WARP (32 threads) per row, reads A[i][:] contiguously (coalesced)
 *                  --variant thread-* : 1 THREAD per row (uncoalesced access to A -> slow baseline)
 *   Mapping      : 256 threads / block, blocks = ceil(n*32/256)
 *
 * Evaluating how the TWO SOLUTION VECTORS are stored (--variant <kernel>-<store>):
 *   pingpong : 2 vectors x, x_new on the GPU, only the pointers are swapped (no copy)
 *   copy     : 2 vectors, but x_new -> x is copied with cudaMemcpy D2D after every iteration
 *   inplace  : a single vector overwritten directly ("asynchronous"/chaotic Jacobi: the result
 *              depends on warp scheduling order, no longer pure Jacobi; saves n*8 bytes)
 *
 * --check K : run the reduction kernel + copy one scalar to the host only every K iterations
 *
 * Timing: t_init = host data generation + cudaMalloc
 *         t_comm = copy A, b to the GPU + copy x back
 *         t_compute = whole iteration loop on the GPU (incl. copying convergence scalars back)
 */
#include "common.h"
#include <cuda_runtime.h>

#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(3); } } while (0)

#define TPB 256

__inline__ __device__ double warp_sum(double v)
{
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

/* 1 warp per row */
__global__ void k_jacobi_warp(const double *__restrict__ A, const double *__restrict__ b,
                              const double *x, double *xn, double *dv, double *rv, long long n)
{
    long long row = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= n) return;
    const double *Ai = A + row * n;
    double s = 0.0;
    for (long long j = lane; j < n; j += 32) s += Ai[j] * x[j];
    s = warp_sum(s);
    if (lane == 0) {
        double r = b[row] - s, d = r / Ai[row];
        xn[row] = x[row] + d;
        dv[row] = fabs(d);
        rv[row] = r * r;
    }
}

/* 1 thread per row */
__global__ void k_jacobi_thread(const double *__restrict__ A, const double *__restrict__ b,
                                const double *x, double *xn, double *dv, double *rv, long long n)
{
    long long row = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    const double *Ai = A + row * n;
    double s = 0.0;
    for (long long j = 0; j < n; ++j) s += Ai[j] * x[j];
    double r = b[row] - s, d = r / Ai[row];
    xn[row] = x[row] + d;
    dv[row] = fabs(d);
    rv[row] = r * r;
}

/* single-block reduction: op = 0 -> max, op = 1 -> sum */
__global__ void k_reduce(const double *v, long long n, int op, double *out)
{
    __shared__ double sh[1024];
    double acc = 0.0;
    for (long long i = threadIdx.x; i < n; i += blockDim.x)
        acc = op ? acc + v[i] : fmax(acc, v[i]);
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh[threadIdx.x] = op ? sh[threadIdx.x] + sh[threadIdx.x + k]
                                                  : fmax(sh[threadIdx.x], sh[threadIdx.x + k]);
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = sh[0];
}

int main(int argc, char **argv)
{
    Config cfg;
    if (cfg_parse(&cfg, argc, argv)) return 1;
    if (strcmp(cfg.variant, "default") == 0) cfg.variant = "warp-pingpong";
    if (strcmp(cfg.method, "jacobi") != 0) { fprintf(stderr, "CUDA version implements Jacobi only\n"); return 1; }
    const int k_warp = strncmp(cfg.variant, "warp", 4) == 0;
    const int k_thread = strncmp(cfg.variant, "thread", 6) == 0;
    const int s_ping = strstr(cfg.variant, "pingpong") != NULL;
    const int s_copy = strstr(cfg.variant, "copy") != NULL;
    const int s_inpl = strstr(cfg.variant, "inplace") != NULL;
    if (!(k_warp || k_thread) || !(s_ping || s_copy || s_inpl)) {
        fprintf(stderr, "variant must look like {warp|thread}-{pingpong|copy|inplace}\n");
        return 1;
    }
    const int stop_resid = strcmp(cfg.stop, "resid") == 0;
    const long long n = cfg.n;

    CK(cudaFree(0)); /* create the context before timing */

    /* ---------------- host initialisation ---------------- */
    double t0 = wtime();
    double *A  = (double *)xmalloc((size_t)n * n * sizeof(double));
    double *b  = (double *)xmalloc((size_t)n * sizeof(double));
    double *xt = (double *)xmalloc((size_t)n * sizeof(double));
    double *x  = (double *)xmalloc((size_t)n * sizeof(double));
    gen_xtrue(cfg.seed, n, xt);
    int ni = (int)n;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < ni; ++i) b[i] = gen_row(cfg.seed, i, n, cfg.alpha, xt, A + (size_t)i * n);
    double bnorm = 0.0;
    for (long long i = 0; i < n; ++i) bnorm += b[i] * b[i];
    bnorm = sqrt(bnorm);

    double *dA, *db, *dx, *dxn, *ddv, *drv, *dscal;
    CK(cudaMalloc(&dA, (size_t)n * n * sizeof(double)));
    CK(cudaMalloc(&db, (size_t)n * sizeof(double)));
    CK(cudaMalloc(&dx, (size_t)n * sizeof(double)));
    if (s_inpl) dxn = dx; else CK(cudaMalloc(&dxn, (size_t)n * sizeof(double)));
    CK(cudaMalloc(&ddv, (size_t)n * sizeof(double)));
    CK(cudaMalloc(&drv, (size_t)n * sizeof(double)));
    CK(cudaMalloc(&dscal, sizeof(double)));
    double t1 = wtime();

    /* ---------------- H2D ---------------- */
    CK(cudaMemcpy(dA, A, (size_t)n * n * sizeof(double), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db, b, (size_t)n * sizeof(double), cudaMemcpyHostToDevice));
    CK(cudaMemset(dx, 0, (size_t)n * sizeof(double)));
    if (!s_inpl) CK(cudaMemset(dxn, 0, (size_t)n * sizeof(double)));
    CK(cudaDeviceSynchronize());
    double t2 = wtime();

    /* ---------------- iteration ---------------- */
    int blocks = k_warp ? (int)((n * 32 + TPB - 1) / TPB) : (int)((n + TPB - 1) / TPB);
    int it = 0, conv = 0;
    while (it < cfg.maxit && !conv) {
        if (k_warp) k_jacobi_warp<<<blocks, TPB>>>(dA, db, dx, dxn, ddv, drv, n);
        else        k_jacobi_thread<<<blocks, TPB>>>(dA, db, dx, dxn, ddv, drv, n);
        if (s_ping) { double *t = dx; dx = dxn; dxn = t; }
        else if (s_copy) CK(cudaMemcpyAsync(dx, dxn, (size_t)n * sizeof(double), cudaMemcpyDeviceToDevice));
        ++it;
        if (it % cfg.check == 0) {
            double v;
            k_reduce<<<1, 1024>>>(stop_resid ? drv : ddv, n, stop_resid, dscal);
            CK(cudaMemcpy(&v, dscal, sizeof(double), cudaMemcpyDeviceToHost)); /* implicit sync */
            conv = stop_resid ? (sqrt(v) / bnorm < cfg.tol) : (v < cfg.tol);
        }
    }
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    double t3 = wtime();

    /* ---------------- D2H ---------------- */
    CK(cudaMemcpy(x, dx, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost));
    double t4 = wtime();

    /* ---------------- verification on the host ---------------- */
    double err = 0.0, rr = 0.0;
    for (long long i = 0; i < n; ++i) {
        const double *Ai = A + i * n;
        double s = 0.0;
        for (long long j = 0; j < n; ++j) s += Ai[j] * x[j];
        rr += (b[i] - s) * (b[i] - s);
        if (fabs(x[i] - xt[i]) > err) err = fabs(x[i] - xt[i]);
    }

    char variant[64];
    snprintf(variant, sizeof variant, "%s-k%d", cfg.variant, cfg.check);
    Result res = {0};
    res.problem = "linsys"; res.impl = "cuda"; res.method = cfg.method; res.variant = variant; res.stop = cfg.stop;
    res.n = n; res.p = blocks * TPB; res.run = cfg.run; res.iters = it; res.converged = conv;
    res.t_init = t1 - t0;
    res.t_comm = (t2 - t1) + (t4 - t3);
    res.t_compute = t3 - t2;
    res.t_total = t4 - t0;
    res.err = err;
    res.resid = sqrt(rr) / bnorm;
    if (!cfg.quiet) result_print(&res);
    result_csv(&res, cfg.csv);

    cudaFree(dA); cudaFree(db); cudaFree(dx); if (!s_inpl) cudaFree(dxn);
    cudaFree(ddv); cudaFree(drv); cudaFree(dscal);
    free(A); free(b); free(xt); free(x);
    return 0;
}
