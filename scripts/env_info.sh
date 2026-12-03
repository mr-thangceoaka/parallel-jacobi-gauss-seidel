#!/usr/bin/env bash
# Print the test environment (CPU/GPU, cores, RAM, OS, compiler, libraries)
cd "$(dirname "$0")/.."
source scripts/env.sh
echo "Measured on: $(date '+%Y-%m-%d %H:%M:%S')"
if command -v powershell >/dev/null 2>&1; then
  powershell -NoProfile -Command '
    $c = Get-CimInstance Win32_Processor
    $o = Get-CimInstance Win32_OperatingSystem
    $m = Get-CimInstance Win32_ComputerSystem
    "CPU: $($c.Name)"
    "Physical cores: $($c.NumberOfCores); logical processors: $($c.NumberOfLogicalProcessors)"
    "Base clock: $($c.MaxClockSpeed) MHz; L2: $($c.L2CacheSize) KB; L3: $($c.L3CacheSize) KB"
    "RAM: {0:N1} GB" -f ($m.TotalPhysicalMemory/1GB)
    "OS: $($o.Caption) $($o.Version) (build $($o.BuildNumber))"
  ' 2>/dev/null | tr -d '\r'
else
  lscpu | grep -E 'Model name|^CPU\(s\)|Core|Socket|L[23]'
  free -h | head -2
  uname -a
fi
echo "Compiler C: $(gcc --version | head -1)"
echo "Optimisation flags: -O3 -march=native -std=c11 (OpenMP: -fopenmp)"
echo "OpenMP (libgomp): _OPENMP = $(echo '_OPENMP' | gcc -fopenmp -E -P - | tail -1)"
if [ -f "/c/Program Files/Microsoft MPI/Bin/mpiexec.exe" ]; then
  v=$(powershell -NoProfile -Command "(Get-Item 'C:\Program Files\Microsoft MPI\Bin\mpiexec.exe').VersionInfo.ProductVersion" 2>/dev/null | tr -d '\r')
  echo "MPI: Microsoft MPI $v"
else
  echo "MPI: $(mpiexec --version 2>&1 | head -1)"
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
fi
NVCC=$(command -v nvcc || ls /c/Program\ Files/NVIDIA\ GPU\ Computing\ Toolkit/CUDA/*/bin/nvcc.exe 2>/dev/null | tail -1)
if [ -n "$NVCC" ]; then
  echo "CUDA: $("$NVCC" --version | grep release)"
  echo "CUDA flags: nvcc -O3 -arch=sm_86 -Xcompiler \"/O2 /openmp\" (host compiler MSVC)"
fi
echo "Python: $(python --version 2>&1); numpy $(python -c 'import numpy;print(numpy.__version__)'); pandas $(python -c 'import pandas;print(pandas.__version__)'); matplotlib $(python -c 'import matplotlib;print(matplotlib.__version__)')"
