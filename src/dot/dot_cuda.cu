/*
 * dot_cuda.cu - Dot product on the GPU (CUDA)
 *
 * PCAM:
 *   Partition    : n products x[i]*y[i]
 *   Communication: hierarchical reduction: warp -> block (shared memory) -> grid
 *   Agglomeration: grid-stride loop, each thread accumulates many elements
 *   Mapping      : blocks = 4 x number of SMs, 256 threads/block
 *
 * --variant atomic  : in-block reduction in shared memory, block results combined with atomicAdd
 * --variant twopass : each block writes a partial sum, a second kernel adds the partials
 * --variant shuffle : in-warp reduction with __shfl_down_sync, then atomicAdd
 *
 * t_comm = H2D copy time of x, y (cudaEvent); t_compute = kernel + copying one scalar back.
 */
#include "common.h"
#include <cuda_runtime.h>

#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(3); } } while (0)

#define TPB 256

__global__ void k_dot_atomic(const double *x, const double *y, long long n, double *out)
{
    __shared__ double sh[TPB];
    double s = 0.0;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        s += x[i] * y[i];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh[threadIdx.x] += sh[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out, sh[0]);
}

__global__ void k_dot_partial(const double *x, const double *y, long long n, double *part)
{
    __shared__ double sh[TPB];
    double s = 0.0;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        s += x[i] * y[i];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh[threadIdx.x] += sh[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) part[blockIdx.x] = sh[0];
}

__global__ void k_sum(const double *part, int m, double *out)
{
    __shared__ double sh[TPB];
    double s = 0.0;
    for (int i = threadIdx.x; i < m; i += blockDim.x) s += part[i];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh[threadIdx.x] += sh[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = sh[0];
}

__inline__ __device__ double warp_sum(double v)
{
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__global__ void k_dot_shuffle(const double *x, const double *y, long long n, double *out)
{
    __shared__ double wsum[TPB / 32];
    double s = 0.0;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        s += x[i] * y[i];
    s = warp_sum(s);
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) wsum[wid] = s;
    __syncthreads();
    if (wid == 0) {
        s = (lane < TPB / 32) ? wsum[lane] : 0.0;
        s = warp_sum(s);
        if (lane == 0) atomicAdd(out, s);
    }
}

int main(int argc, char **argv)
{
    Config cfg;
    if (cfg_parse(&cfg, argc, argv)) return 1;
    if (strcmp(cfg.variant, "default") == 0) cfg.variant = "shuffle";
    long long n = cfg.n;

    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    CK(cudaFree(0)); /* create the context before timing */
    int blocks = prop.multiProcessorCount * 4;

    double t0 = wtime();
    double *x = (double *)xmalloc((size_t)n * sizeof(double));
    double *y = (double *)xmalloc((size_t)n * sizeof(double));
    for (long long i = 0; i < n; ++i) { x[i] = dot_x(cfg.seed, i); y[i] = dot_y(cfg.seed, i); }
    double *dx, *dy, *dout, *dpart;
    CK(cudaMalloc(&dx, (size_t)n * sizeof(double)));
    CK(cudaMalloc(&dy, (size_t)n * sizeof(double)));
    CK(cudaMalloc(&dout, sizeof(double)));
    CK(cudaMalloc(&dpart, blocks * sizeof(double)));
    double t1 = wtime();

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    CK(cudaMemcpy(dx, x, (size_t)n * sizeof(double), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dy, y, (size_t)n * sizeof(double), cudaMemcpyHostToDevice));
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms_h2d = 0.f;
    CK(cudaEventElapsedTime(&ms_h2d, e0, e1));

    double s = 0.0;
    double t2 = wtime();
    for (int r = 0; r < cfg.inner; ++r) {
        if (strcmp(cfg.variant, "twopass") == 0) {
            k_dot_partial<<<blocks, TPB>>>(dx, dy, n, dpart);
            k_sum<<<1, TPB>>>(dpart, blocks, dout);
        } else {
            CK(cudaMemset(dout, 0, sizeof(double)));
            if (strcmp(cfg.variant, "atomic") == 0) k_dot_atomic<<<blocks, TPB>>>(dx, dy, n, dout);
            else if (strcmp(cfg.variant, "shuffle") == 0) k_dot_shuffle<<<blocks, TPB>>>(dx, dy, n, dout);
            else { fprintf(stderr, "invalid variant: %s\n", cfg.variant); return 1; }
        }
        CK(cudaGetLastError());
        CK(cudaMemcpy(&s, dout, sizeof(double), cudaMemcpyDeviceToHost));
    }
    double t3 = wtime();

    double ref = kahan_dot(x, y, n);

    Result res = {0};
    res.problem = "dot"; res.impl = "cuda"; res.method = "dot"; res.variant = cfg.variant; res.stop = "-";
    res.n = n; res.p = blocks * TPB; res.run = cfg.run; res.iters = cfg.inner; res.converged = 1;
    res.t_init = t1 - t0;
    res.t_comm = ms_h2d * 1e-3;
    res.t_compute = (t3 - t2) / cfg.inner;
    res.t_total = res.t_init + res.t_comm + res.t_compute;
    res.err = fabs(s - ref) / fabs(ref);
    res.resid = s;
    if (!cfg.quiet) result_print(&res);
    result_csv(&res, cfg.csv);

    cudaFree(dx); cudaFree(dy); cudaFree(dout); cudaFree(dpart);
    free(x); free(y);
    return 0;
}
