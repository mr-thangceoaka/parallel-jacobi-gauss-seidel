#!/usr/bin/env bash
# Build the CPU versions (sequential, OpenMP, MPI) with GCC.
# Usage: bash scripts/build.sh
# Overridable environment variables: CC, CFLAGS, MPI_INC, MPI_LIB
set -euo pipefail
cd "$(dirname "$0")/.."

CC=${CC:-gcc}
CFLAGS=${CFLAGS:-"-O3 -march=native -std=c11 -Wall -Wextra -Wno-unused-parameter"}
mkdir -p bin

# MS-MPI SDK location on Windows; on Linux mpicc is used instead
if command -v mpicc >/dev/null 2>&1; then
    MPICC="mpicc"; MPIFLAGS=()
else
    MPI_INC=${MPI_INC:-"/c/Program Files (x86)/Microsoft SDKs/MPI/Include"}
    MPI_LIB=${MPI_LIB:-"/c/Program Files (x86)/Microsoft SDKs/MPI/Lib/x64"}
    MPICC="$CC"; MPIFLAGS=("-I$MPI_INC" "-L$MPI_LIB" -lmsmpi)
fi

set -x
$CC $CFLAGS -Iinclude src/dot/dot_seq.c            -o bin/dot_seq    -lm
$CC $CFLAGS -Iinclude -fopenmp src/dot/dot_omp.c   -o bin/dot_omp    -lm
$CC $CFLAGS -Iinclude src/linsys/linsys_seq.c      -o bin/linsys_seq -lm
$CC $CFLAGS -Iinclude -fopenmp src/linsys/linsys_omp.c -o bin/linsys_omp -lm
$MPICC $CFLAGS -Iinclude src/dot/dot_mpi.c         -o bin/dot_mpi    "${MPIFLAGS[@]}" -lm
$MPICC $CFLAGS -Iinclude src/linsys/linsys_mpi.c   -o bin/linsys_mpi "${MPIFLAGS[@]}" -lm
set +x
echo "CPU build done -> bin/"
