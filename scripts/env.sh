#!/usr/bin/env bash
# Tool paths (sourced by the other scripts)
if ! command -v mpiexec >/dev/null 2>&1 && [ -d "/c/Program Files/Microsoft MPI/Bin" ]; then
    export PATH="/c/Program Files/Microsoft MPI/Bin:$PATH"
fi
MPIEXEC=mpiexec
export MPIEXEC
# Note: MinGW libgomp (Windows) does not support OMP_PROC_BIND/OMP_PLACES;
# on Linux set OMP_PROC_BIND=close OMP_PLACES=cores to pin threads.
