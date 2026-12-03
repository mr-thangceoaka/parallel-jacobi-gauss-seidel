@echo off
REM Build the CUDA versions on Windows (needs CUDA Toolkit + Visual Studio Build Tools C++)
REM Usage: scripts\build_cuda.bat   [ARCH defaults to sm_86 = RTX 30xx]
chcp 65001 >nul
setlocal
cd /d "%~dp0\.."
if "%ARCH%"=="" set ARCH=sm_86

where cl >nul 2>nul
if errorlevel 1 (
  for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VSDIR=%%i
)
if defined VSDIR call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul

if not exist bin mkdir bin
nvcc -O3 -arch=%ARCH% -Iinclude -Xcompiler "/O2 /openmp" src\dot\dot_cuda.cu -o bin\dot_cuda.exe || exit /b 1
nvcc -O3 -arch=%ARCH% -Iinclude -Xcompiler "/O2 /openmp" src\linsys\linsys_cuda.cu -o bin\linsys_cuda.exe || exit /b 1
del /q bin\*.exp bin\*.lib 2>nul
echo CUDA build done -^> bin\
endlocal
