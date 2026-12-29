#!/usr/bin/env bash
if ! command -v mpiexec >/dev/null 2>&1 && [ -d "/c/Program Files/Microsoft MPI/Bin" ]; then
    export PATH="/c/Program Files/Microsoft MPI/Bin:$PATH"
fi
MPIEXEC=mpiexec
export MPIEXEC
