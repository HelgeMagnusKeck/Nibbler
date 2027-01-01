# Platforms

The server and the SDK build and run on four: Windows 11 and Linux, each on Arm and on x64 (Intel and AMD processors). For
which of them and for which GPUs a kernel is made, its README says; at run time `runs_on` checks the GPU, and a file for
another platform is refused when it is loaded.

## Graphics cards

A kernel is written for the GPUs of one maker, and its repository is named after it: `Nibbler-Kernel-Nvidia-<model>`,
`Nibbler-Kernel-AMD-<model>`. The server has no code for any GPU. A kernel names the maker of its GPUs (`Kernel::gpu`),
starts the GPU when the server asks for it, and tells how much memory is free; the server compares that with what a
model needs. Several kernels, also for GPUs of different makers, work in one server.

| | Where |
| --- | --- |
| Which GPUs a model runs on | `gpus` in the kernel's `model.json`: `nvidia:12.1` is a maker and an architecture. Installers and the app compare it with the computer's GPUs ([kernels.md](kernels.md)) |
| Whether the kernel runs on the one it finds | `Kernel::runs_on` |
| Starting the GPU, its memory | `Kernel::gpu`, a `Gpu` of `sdk/api/kernel.h` |
| Helpers for NVIDIA GPUs, on CUDA | `sdk/nvidia`, with the `Gpu` for them, `gpu::kNvidia` |

Most kernels in `kernels.json` are for NVIDIA GPUs; the one for AMD's, `qwen4_amd`, is experimental and brings its own
`Gpu`, two functions, as every kernel for other GPUs does. Helpers for another maker's GPUs would be a folder beside
`sdk/nvidia`. Installers and the app recognise AMD GPUs too: by the driver's
topology in Linux, by the number of the device in Windows.

## What differs

| | Windows | Linux |
| --- | --- | --- |
| Compiler | MSVC | GCC 14 |
| CUDA, for NVIDIA GPUs | 13.5 | 13.0: its programs run with driver 580 and newer |
| Kernel file | `kernel.dll` | `kernel.so`, position independent, one visible symbol (`cmake/kernel.map`) |
| Names of files | UTF-8 in the whole process, kernels included (`server/nibbler.manifest`) | as they are |
| Downloads | WinHTTP | libcurl (`libcurl4-openssl-dev` to build) |
| Installer | `install.ps1`, for Windows PowerShell 5.1 and PowerShell 7, plain ASCII | `install.sh` for bash, with the system's Python 3 for JSON |
| Sleep and the display | no sleep while the server runs; the display stays on while a model on an NVIDIA GPU works ([settings.md](settings.md#the-display)) | as the system is set |
| Being asked to stop | Ctrl+C, a closed console, the event `Local\nibbler-stop-<process id>` | SIGINT, SIGTERM, SIGHUP |
| Where GPU memory landed | the system's counters say it; the arena checks | no counter |
| Pinned memory | `cudaHostAlloc` | own pages, faulted in by several threads, then registered: several times faster |

| | Arm | x64 |
| --- | --- | --- |
| Host code for | the cores of the computer that builds (`NIBBLER_MCPU` names others) | AVX2, FMA, BMI |

Host arithmetic rounds the same everywhere: no fused multiply-add unless the source writes one, `char` is signed.

## Pairs of files

Where the systems differ in more than a few lines, a header has two sources, `x_windows.cpp` and `x_linux.cpp`:
`server/process`, `server/media/program`, `server/media/fetch/network`, `sdk/nvidia/device`. `sdk/sys/linux.h` has the
small system calls the Linux sides share.

## WSL

The Linux version runs in WSL 2 with the Windows driver. `build.sh` started from a Windows drive (`/mnt/c/...`) builds
in `~/nibbler-build/<folder>/<build name>`, because compiling into a Windows drive is several times slower.
