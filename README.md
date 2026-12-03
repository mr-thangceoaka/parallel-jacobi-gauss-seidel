# Parallel Iterative Solvers for Linear Systems (Jacobi, Gauss-Seidel)

Course project — **Parallel Computing**, semester 2026.1
Topic 1: *Solving linear systems with iterative methods (Jacobi, Gauss-Seidel)*

Team: **Pham Duc Chien** (20227009), **Nguyen Toan Thang** (20227068)

| Part | Content |
|---|---|
| A1 — common task | Dot product of two vectors: sequential, OpenMP (5 ways to organise the reduction), MPI (Reduce / Allreduce, local generation / Scatter), CUDA (atomic / two-pass / warp-shuffle) |
| A2 — group task | Dense, diagonally dominant system `Ax = b`: Jacobi & Gauss-Seidel — sequential, OpenMP, MPI (row partitioning + vector gathering), CUDA (evaluating how the two solution vectors are stored) |

## Repository layout

```
include/common.h            shared utilities: timer, deterministic data generator, CLI, CSV output
src/dot/                    A1: dot_seq.c, dot_omp.c, dot_mpi.c, dot_cuda.cu
src/linsys/                 A2: linsys_seq.c, linsys_omp.c, linsys_mpi.c, linsys_cuda.cu
scripts/build.sh            build the CPU versions (gcc: seq, OpenMP, MPI)
scripts/build_cuda.bat      build the CUDA versions (nvcc + MSVC)
scripts/run_experiments.sh  run every experiment (5 runs per configuration) -> results/raw/*.csv
scripts/analyze.py          statistics (median, min-max, IQR, std), speedup, efficiency, figures
scripts/env_info.sh         record the environment (CPU/GPU, RAM, OS, compiler, libraries)
tests/run_tests.sh          correctness test suite on small inputs
results/                    result data (CSV), figures (figures/), env.txt
docs/                       report and slides
```

## Data

No download is needed: every program **generates deterministic data** from `--seed` (default 2026)
using the `splitmix64(seed, i, j)` hash. An element's value depends only on its index `(i, j)`, so
every version and every partitioning (number of threads, number of ranks) sees **the same problem**
→ fair comparison, and each MPI rank can generate its own part without communication.

* Dot product: `x_i ~ U[0,1)`, `y_i ~ U[-0.5,0.5)`; the reference value is a Kahan-compensated sum.
* Linear system: `A_ij ~ U[0,1)` (j≠i), `A_ii = α·Σ_{j≠i} A_ij` (default α = 1.2), exact solution
  `x*_j = 1 + U[0,1)`, `b = A x*`. The spectral radius of the Jacobi iteration matrix is exactly
  `1/α` → the number of iterations is controllable; knowing `x*` gives the true error `‖x − x*‖∞`.

## Requirements

* GCC with OpenMP (tested: MSYS2 MinGW-w64 GCC 12.2), Git Bash or a Linux shell
* MPI: MS-MPI 10.1 (Windows: `winget install Microsoft.msmpi Microsoft.msmpisdk`) or OpenMPI/MPICH (Linux, via `mpicc`)
* CUDA Toolkit + Visual Studio Build Tools (C++) for the GPU version (Windows), or nvcc + gcc (Linux)
* Python 3 with `pandas` and `matplotlib` for the analysis

## Reproducing the results

```bash
# 1. Build
bash scripts/build.sh                 # bin/dot_seq, dot_omp, dot_mpi, linsys_seq, linsys_omp, linsys_mpi
cmd //c scripts\\build_cuda.bat       # bin/dot_cuda, linsys_cuda (Windows; see the nvcc lines for Linux)

# 2. Correctness tests (small inputs, every variant)
bash tests/run_tests.sh

# 3. Experiments (about 30-60 minutes) and analysis
bash scripts/run_experiments.sh       # or pick groups: env dot jacobi sync gs cuda
python scripts/analyze.py             # -> results/summary.csv, results/speedup.csv, results/figures/*.png
```

Quick smoke run: `RUNS=2 LS_SIZES="500 1000" DOT_SIZES="1000000" bash scripts/run_experiments.sh dot jacobi`.

## Running a single program

Common options (see `--help`):

| Option | Meaning |
|---|---|
| `--n N` | size (vector length / matrix order) |
| `--p P` | number of OpenMP threads (MPI: number of ranks comes from `mpiexec -n`) |
| `--method jacobi\|gs` | iterative method |
| `--variant V` | implementation variant (table below) |
| `--stop diff\|resid` | stopping criterion: `‖x^{k+1}-x^k‖∞ < tol` or `‖b-Ax^k‖₂/‖b‖₂ < tol` |
| `--tol`, `--maxit`, `--alpha`, `--seed` | tolerance (1e-8), max iterations, dominance factor, seed |
| `--check K` | compute the reduction / test convergence only every K iterations (less synchronisation) |
| `--dist gen\|scatter` | MPI: each rank generates its rows / rank 0 generates and `MPI_Scatterv`s |
| `--inner R` | (dot) repeat the kernel R times and average |
| `--run r --csv f.csv` | append one result row to a CSV file |

Variants:

| Program | `--variant` |
|---|---|
| `dot_omp` | `reduction`, `critical`, `atomic`, `falseshare`, `padded` |
| `dot_mpi` | `allreduce`, `reduce` |
| `dot_cuda` | `atomic`, `twopass`, `shuffle` |
| `linsys_omp --method jacobi` | `forred` (parallel for each iteration), `persist` (one parallel region + omp for reduction), `crit` (combine with critical) |
| `linsys_omp --method gs` | `rowdot` (exact GS, parallel dot product per row), `block` (block GS / hybrid with Jacobi) |
| `linsys_mpi` | `allgather` (`MPI_Allgatherv`), `gatherbc` (`MPI_Gatherv` + `MPI_Bcast`); `--method gs` = block GS |
| `linsys_cuda` | `{warp\|thread}-{pingpong\|copy\|inplace}` |

Examples:

```bash
bin/linsys_seq --n 5000 --method jacobi
bin/linsys_omp --n 5000 --p 8 --variant persist --check 10 --stop resid
mpiexec -n 4 bin/linsys_mpi --n 5000 --variant allgather --dist scatter
bin/linsys_cuda --n 10000 --variant warp-pingpong
bin/dot_omp --n 100000000 --p 8 --variant padded
```

## Result CSV format

`problem,impl,method,variant,stop,n,p,run,iters,converged,t_init,t_compute,t_comm,t_total,err,resid`

* `t_init`: data generation + allocation (+ Scatter distribution for MPI)
* `t_compute`: iteration loop; for MPI it does **not** include communication
* `t_comm`: MPI — Allgatherv / Gatherv+Bcast + Allreduce (including waiting caused by load imbalance); CUDA — H2D/D2H copies
* `t_total`: total time from the start of initialisation until the solution is available
* `err`: system — `‖x − x*‖∞`; dot — relative error vs. the Kahan sum
* `resid`: system — `‖b − Ax‖₂ / ‖b‖₂`; dot — the dot product value
* MPI reports the **maximum** over all ranks.

## Third-party code

No external libraries besides OpenMP, MPI (MS-MPI) and the CUDA runtime. The `splitmix64` hash
follows the public-domain algorithm by Sebastiano Vigna.
