@echo off
REM Build the CUDA versions on Windows (needs CUDA Toolkit + Visual Studio Build Tools C++)
REM Usage: scripts\build_cuda.bat   [set ARCH=sm_XX to override, default sm_86 = RTX 30xx]
chcp 65001 >nul
setlocal
cd /d "%~dp0\.."
if "%ARCH%"=="" set ARCH=sm_86

REM Git Bash drops variables with parentheses such as ProgramFiles(x86): use a fallback
set "PF86=%ProgramFiles(x86)%"
if "%PF86%"=="" set "PF86=C:\Program Files (x86)"
if "%ProgramFiles%"=="" set "ProgramFiles=C:\Program Files"

REM --- MSVC environment (cl.exe), needed by nvcc on Windows ---
where cl >nul 2>nul
if not errorlevel 1 goto have_cl
REM search the default Visual Studio install locations
if not defined VSDIR for /d %%d in ("%ProgramFiles%\Microsoft Visual Studio\*" "%PF86%\Microsoft Visual Studio\*") do for /d %%e in ("%%~d\*") do if exist "%%~e\VC\Auxiliary\Build\vcvars64.bat" set "VSDIR=%%~e"
if not defined VSDIR (echo Visual Studio C++ Build Tools not found & exit /b 1)
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
:have_cl

REM --- nvcc ---
where nvcc >nul 2>nul
if not errorlevel 1 goto have_nvcc
if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin;%PATH%"
where nvcc >nul 2>nul
if not errorlevel 1 goto have_nvcc
for /d %%d in ("%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v*") do set "CUDA_DIR=%%~d"
if defined CUDA_DIR set "PATH=%CUDA_DIR%\bin;%PATH%"
:have_nvcc

if not exist bin mkdir bin
nvcc -O3 -arch=%ARCH% -Iinclude -Xcompiler "/O2 /openmp" src\dot\dot_cuda.cu -o bin\dot_cuda.exe || exit /b 1
nvcc -O3 -arch=%ARCH% -Iinclude -Xcompiler "/O2 /openmp" src\linsys\linsys_cuda.cu -o bin\linsys_cuda.exe || exit /b 1
del /q bin\*.exp bin\*.lib 2>nul
echo CUDA build done -^> bin\
endlocal
