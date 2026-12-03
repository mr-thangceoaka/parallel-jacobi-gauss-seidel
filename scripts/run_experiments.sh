#!/usr/bin/env bash
# Run all experiments, RUNS times per configuration (default 5), CSV output in results/raw/
# Usage:  bash scripts/run_experiments.sh [group ...]
#   groups: env dot jacobi sync gs cuda   (default: all)
# Environment variables: RUNS=5  THREADS="1 2 4 8 16"  RANKS="1 2 4 8"
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

RUNS=${RUNS:-5}
THREADS=${THREADS:-"1 2 4 8 16"}
RANKS=${RANKS:-"1 2 4 8"}
DOT_SIZES=${DOT_SIZES:-"1000000 10000000 100000000"}
LS_SIZES=${LS_SIZES:-"2000 5000 10000"}
RAW=results/raw
mkdir -p "$RAW"
GROUPS_TO_RUN=${*:-"env dot jacobi sync gs cuda"}

has_cuda() { [ -x bin/linsys_cuda.exe ] || [ -x bin/linsys_cuda ]; }

# rep <csv> <command...> : run RUNS times, passing --run r and --csv
rep() {
  local csv=$1; shift
  for r in $(seq 1 "$RUNS"); do
    "$@" --run "$r" --csv "$csv" --quiet || echo "ERROR: $*" >&2
  done
  echo "  done: $*"
}

for g in $GROUPS_TO_RUN; do
case $g in
env)
  bash scripts/env_info.sh > results/env.txt
  echo "== Environment -> results/env.txt" ;;

dot)
  echo "== A1: dot product"
  CSV=$RAW/dot.csv
  for n in $DOT_SIZES; do
    inner=10; [ "$n" -ge 100000000 ] && inner=3
    rep $CSV bin/dot_seq --n $n --inner $inner
    for v in reduction critical atomic falseshare padded; do
      for p in $THREADS; do rep $CSV bin/dot_omp --n $n --p $p --variant $v --inner $inner; done
    done
    for p in $RANKS; do
      rep $CSV $MPIEXEC -n $p bin/dot_mpi --n $n --variant allreduce --dist gen --inner $inner
      rep $CSV $MPIEXEC -n $p bin/dot_mpi --n $n --variant reduce --dist gen --inner $inner
      rep $CSV $MPIEXEC -n $p bin/dot_mpi --n $n --variant allreduce --dist scatter --inner $inner
    done
    if has_cuda; then
      for v in atomic twopass shuffle; do rep $CSV bin/dot_cuda --n $n --variant $v --inner $inner; done
    fi
  done ;;

jacobi)
  echo "== A2.1: Jacobi - scaling with problem size and number of threads/processes"
  CSV=$RAW/jacobi.csv
  for n in $LS_SIZES; do
    rep $CSV bin/linsys_seq --n $n --method jacobi
    for p in $THREADS; do rep $CSV bin/linsys_omp --n $n --p $p --method jacobi --variant persist; done
    for p in $RANKS;   do rep $CSV $MPIEXEC -n $p bin/linsys_mpi --n $n --method jacobi --variant allgather --dist gen; done
    has_cuda && rep $CSV bin/linsys_cuda --n $n --variant warp-pingpong
  done ;;

sync)
  echo "== A2.2: reduction organisation / stopping criterion / test frequency / vector gathering"
  CSV=$RAW/sync.csv
  for n in 2000 5000; do
    rep $CSV bin/linsys_seq --n $n --method jacobi --stop diff
    rep $CSV bin/linsys_seq --n $n --method jacobi --stop resid
    for s in diff resid; do for k in 1 10; do
      for v in forred persist crit; do
        for p in 8 16; do rep $CSV bin/linsys_omp --n $n --p $p --variant $v --stop $s --check $k; done
      done
      for v in allgather gatherbc; do for d in gen scatter; do
        rep $CSV $MPIEXEC -n 8 bin/linsys_mpi --n $n --variant $v --dist $d --stop $s --check $k
      done; done
    done; done
  done ;;

gs)
  echo "== A2.3: Gauss-Seidel"
  CSV=$RAW/gs.csv
  for n in $LS_SIZES; do
    rep $CSV bin/linsys_seq --n $n --method gs
    for p in $THREADS; do rep $CSV bin/linsys_omp --n $n --p $p --method gs --variant block; done
    if [ "$n" -le 5000 ]; then
      for p in 2 4 8 16; do rep $CSV bin/linsys_omp --n $n --p $p --method gs --variant rowdot; done
    fi
    for p in $RANKS; do rep $CSV $MPIEXEC -n $p bin/linsys_mpi --n $n --method gs; done
  done ;;

cuda)
  if has_cuda; then
    echo "== A2.4: GPU - storing the two solution vectors, kernel mapping, test frequency"
    CSV=$RAW/cuda.csv
    for n in $LS_SIZES; do
      for kern in warp thread; do for s in pingpong copy inplace; do for k in 1 10; do
        rep $CSV bin/linsys_cuda --n $n --variant $kern-$s --check $k
      done; done; done
    done
  else
    echo "!! CUDA version not built (scripts/build_cuda.bat) - skipped"
  fi ;;
*) echo "Unknown group: $g" ;;
esac
done
echo "Finished. Next: python scripts/analyze.py"
