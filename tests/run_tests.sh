#!/usr/bin/env bash
# Correctness test suite: run every version / variant on small inputs and check
#   - linsys: converged (converged=1) and ||x - x*||_inf < 1e-6
#   - dot   : relative error vs. Kahan sum < 1e-10
# Extra check: the Jacobi iteration count of every parallel version must EQUAL the
# sequential one (Jacobi is deterministic; parallelisation must not change it).
# Usage: bash tests/run_tests.sh
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

OUT=tests/test_out.csv
rm -f "$OUT"
N=300          # small size
ND=100003      # vector length (prime -> uneven split across threads/ranks)

run() { echo "  \$ $*"; "$@" --quiet --csv "$OUT" || echo "FAILED_TO_RUN,$*" >> tests/failed_runs.txt; }
rm -f tests/failed_runs.txt

echo "== dot product =="
run bin/dot_seq --n $ND
for v in reduction critical atomic falseshare padded; do
  for p in 1 3 8; do run bin/dot_omp --n $ND --p $p --variant $v; done
done
for v in reduce allreduce; do for d in gen scatter; do
  for p in 1 3 4; do run $MPIEXEC -n $p bin/dot_mpi --n $ND --variant $v --dist $d; done
done; done
if [ -x bin/dot_cuda.exe ] || [ -x bin/dot_cuda ]; then
  for v in atomic twopass shuffle; do run bin/dot_cuda --n $ND --variant $v; done
fi

echo "== linear system =="
for m in jacobi gs; do for s in diff resid; do run bin/linsys_seq --n $N --method $m --stop $s; done; done
for v in forred persist crit; do for k in 1 7; do for p in 1 3 8; do
  run bin/linsys_omp --n $N --p $p --variant $v --check $k
done; done; done
for v in rowdot block; do for p in 1 3 8; do run bin/linsys_omp --n $N --p $p --method gs --variant $v; done; done
for v in allgather gatherbc; do for d in gen scatter; do for p in 1 3 4; do
  run $MPIEXEC -n $p bin/linsys_mpi --n $N --variant $v --dist $d
done; done; done
for p in 1 3 4; do run $MPIEXEC -n $p bin/linsys_mpi --n $N --method gs; done
if [ -x bin/linsys_cuda.exe ] || [ -x bin/linsys_cuda ]; then
  for k in warp thread; do for s in pingpong copy inplace; do
    run bin/linsys_cuda --n $N --variant $k-$s
  done; done
  run bin/linsys_cuda --n $N --check 10 --stop resid
fi

echo
echo "== Results =="
awk -F, '
NR == 1 { next }
{
  total++
  ok = 1
  if ($1 == "dot")   { if ($15 + 0 > 1e-10) ok = 0 }
  else               { if ($10 != 1 || $15 + 0 > 1e-6) ok = 0 }
  # deterministic Jacobi (check=1, stop=diff): iteration count must match sequential
  if ($1 == "linsys" && $3 == "jacobi" && $5 == "diff") {
    if ($2 == "seq") ref = $9
    else if ($4 ~ /-k1$/ && $4 !~ /inplace/) { if (ref != "" && $9 != ref) { ok = 0; why = " (iters " $9 " != seq " ref ")" } }
  }
  if (!ok) { fail++; print "FAIL: " $0 why; why = "" }
}
END {
  printf("%d/%d tests passed\n", total - fail, total)
  exit fail > 0
}' "$OUT"
status=$?
if [ -s tests/failed_runs.txt ]; then echo "Some commands failed to run:"; cat tests/failed_runs.txt; status=1; fi
exit $status
