@echo off
rem Builds the server and its kernels on Windows with MSVC and Ninja, for the processor of this computer. Kernels for
rem NVIDIA GPUs also need CUDA 13.5.
rem
rem usage: build.cmd <build name> [kernels=<name>+<name>...] [target ...]
rem   build name   a folder under build\; builds with different names can run at the same time
rem   kernels      folders under kernels\ joined with +, or none; without it every kernel that is there
rem   target       Ninja targets; none builds everything
rem The programs land in build\<build name>\bin, the kernel files in bin\kernels.
rem
rem CUDA_DIR names the CUDA toolkit; without it the one NVIDIA's installer set up, else %USERPROFILE%\cuda-13.5. Where
rem there is none, or with CUDA_DIR=none, the kernels for NVIDIA GPUs are left out.
rem NIBBLER_CMAKE_ARGS: more cmake options, e.g. -DNIBBLER_RELEASE=ON
setlocal
if "%~1"=="" (
    echo usage: build.cmd ^<build name^> [kernels=^<name^>+^<name^>...] [target ...]
    exit /b 2
)
rem Windows' own architecture, from the registry: %PROCESSOR_ARCHITECTURE% says AMD64 in an emulated x64 shell.
set "VCVARS=vcvars64.bat"
reg query "HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Environment" /v PROCESSOR_ARCHITECTURE | findstr /i "ARM64" >nul && set "VCVARS=vcvarsarm64.bat"
set "PATH=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer;%PATH%"
set "VS="
for /f "usebackq delims=" %%i in (`vswhere.exe -latest -products * -property installationPath`) do set "VS=%%i"
if not defined VS (
    echo Visual Studio or its Build Tools not found: install them with the C++ workload
    exit /b 1
)
call "%VS%\VC\Auxiliary\Build\%VCVARS%" >nul || exit /b 1
if /i "%CUDA_DIR%"=="none" goto no_cuda
if not defined CUDA_DIR goto find_cuda
if exist "%CUDA_DIR%\bin\nvcc.exe" goto cuda
echo there is no CUDA toolkit in CUDA_DIR, %CUDA_DIR%
exit /b 1
:find_cuda
set "CUDA_DIR=%CUDA_PATH_V13_5%"
if not exist "%CUDA_DIR%\bin\nvcc.exe" set "CUDA_DIR=%USERPROFILE%\cuda-13.5"
if exist "%CUDA_DIR%\bin\nvcc.exe" goto cuda
echo CUDA 13.5 not found: the kernels for NVIDIA GPUs are left out. For them install the CUDA Toolkit 13.5, or set
echo CUDA_DIR to its folder.
:no_cuda
set "CUDA=OFF"
goto tools
:cuda
set "CUDA=ON"
set "CUDA_PATH=%CUDA_DIR%"
set "CUDAToolkit_ROOT=%CUDA_DIR%"
set "CUDACXX=%CUDA_DIR%\bin\nvcc.exe"
set "PATH=%CUDA_DIR%\bin;%CUDA_DIR%\bin\x64;%PATH%"
:tools
set "ROOT=%~dp0"
set "B=%ROOT%build\%~1"
rem cmd splits "kernels=a+b" at the = into two arguments
set "KERNELS=all"
if /i "%~2"=="kernels" (
    set "KERNELS=%~3"
    shift /2
    shift /2
)
set "TARGETS="
:next
if "%~2"=="" goto run
set "TARGETS=%TARGETS% %~2"
shift /2
goto next
:run
if not exist "%B%\tmp" mkdir "%B%\tmp"
set "TEMP=%B%\tmp"
set "TMP=%B%\tmp"
cmake -S "%ROOT%." -B "%B%" -G Ninja -DCMAKE_BUILD_TYPE=Release "-DNIBBLER_KERNELS=%KERNELS%" -DNIBBLER_CUDA=%CUDA% %NIBBLER_CMAKE_ARGS% >"%B%\configure.log" 2>&1
if errorlevel 1 (
    type "%B%\configure.log"
    exit /b 1
)
if defined TARGETS (cmake --build "%B%" --target %TARGETS%) else (cmake --build "%B%")
exit /b %ERRORLEVEL%
