# Linux (DGX Spark)

The DGX Spark has the same GPU as the N1X: GB10, Blackwell sm_121a with 48 SMs, and 128 GB of LPDDR5X that the GPU and
the CPU share. It ships with Linux (DGX OS), not Windows. The Linux build compiles the same kernels, the same model code
and the same server defaults with GCC and CUDA 13.5 for aarch64. Only the platform layer differs: the calls into Win32.
No `.cu` file and no line of model arithmetic differs between the two builds.

This page explains how the platform layer is built and how to keep both builds compiling. How to build and run:
[README, Linux (DGX Spark)](../README.md#linux-dgx-spark). The numbers: [BENCHMARKS.md, DGX Spark](../BENCHMARKS.md#dgx-spark-gb10-linux).

## The rule: Windows code stays as it is

Every change to a shared file is an `#ifdef _WIN32` / `#else` pair, or a block under `#ifndef _WIN32`. The Windows side
of every pair is the code from before, byte for byte, so the Windows build compiles exactly what it compiled before.
The Linux side does the same job with POSIX, Linux or CUDA calls: the same limits, the same error messages, the same
results.

Three headers in `linux/` keep the number of `#ifdef`s small:

| Header | Used how | What it holds |
| --- | --- | --- |
| `linux/crt_compat.h` | force-included into every Linux compile (`-include`, root `CMakeLists.txt`) | the Microsoft C runtime names the sources use: `_wfopen`, `_fseeki64`, `_ftelli64`, `_putenv_s`, `_stricmp`, `_strnicmp`, `_alloca` |
| `linux/include/intrin.h` | on the include path on Linux only | the MSVC intrinsics the sources use (`_CountTrailingZeros*`, `_CountLeadingZeros*`, `__prefetch`) on GCC builtins |
| `linux/win32_min.h` | included in place of `<windows.h>` where only small things are needed | `Sleep`, `SwitchToThread`, `WaitOnAddress` / `WakeByAddress*` on a process-private futex, events (`CreateEventW`, `SetEvent`, `WaitForSingleObject`) on a mutex and a condition variable, `TRUE`/`FALSE`, `DWORD` |
| `linux/test_platform.h` | tests only | fast-core pinning, machine load from `/proc/stat`, a read-only `FileView` on `mmap` |
| `linux/test_net.h` | the HTTP tests' own clients, in place of `<winsock2.h>` | the Winsock names those clients use (`SOCKET`, `closesocket`, `ioctlsocket`, `WSAGetLastError`, the `WSAE*` codes they compare with) on POSIX sockets; `WSAStartup` ignores `SIGPIPE`, so a write to a closed connection fails instead of ending the test |

The larger subsystems (HTTP server, file reads, processes, URL fetch) get their own `#else` branch in their own file,
written against Linux directly rather than through a Win32 emulation.

## What maps to what

| Area | Windows | Linux | Where |
| --- | --- | --- | --- |
| Model reads | unbuffered `CreateFileW` (`FILE_FLAG_NO_BUFFERING`) with overlapped reads on an I/O completion port | `O_DIRECT` + `pread` on a pool of reader threads; their completions go through one queue, as the port's packets do. Load: 10.05 s, 4.48 GB/s | `src/load/reader.cpp` |
| Small file reads | `CreateFileW` + `ReadFile` | `open` + `pread` | `src/model/safetensors.cpp`, `src/text/tokenizer.cpp`, `src/vision/tower.cpp` |
| HTTP server | Winsock: `WSAEventSelect` on the listener, overlapped `WSARecv` / `WSASend` waited on together with the server's drain and kill events | non-blocking sockets + `poll`, `accept4`; the drain and kill events are `eventfd`s that stay readable once set (manual reset, as the Windows events); `sendmsg` for header + body in one call | `src/net/server.cpp` |
| Has the client gone? (`Response::cancelled()`) | the status word of the read kept in flight while the handler runs | `poll` for `POLLIN \| POLLRDHUP` on that socket, at most once per 20 µs (a system call, where Windows reads a word); when `poll` says readable without `POLLRDHUP`, as it can while the kernel takes in the peer's FIN, a `MSG_PEEK` decides | `src/net/server.cpp` |
| Request body memory | `VirtualAlloc` with guard pages | `mmap` + `mprotect` (`PROT_NONE` guards), `madvise` to give pages back | `src/net/server.cpp` |
| Threads | `CreateThread`, `SetThreadDescription`, `WaitForSingleObject` with a timeout | `pthread_create`, `pthread_setname_np`, `pthread_timedjoin_np` | `src/net/server.cpp` |
| Waiting on a word | `WaitOnAddress` / `WakeByAddress*` | `futex` (`FUTEX_WAIT_PRIVATE` / `FUTEX_WAKE_PRIVATE`) | `linux/win32_min.h` |
| FFmpeg and ffprobe | `CreateProcessW` with pipes and a job object, a time limit | `posix_spawn` with `pipe2` pipes, `poll` for the time limit, `kill` + `waitpid`; temp files from `mkstemp` | `src/media/process.cpp` |
| Pictures by URL | WinHTTP | libcurl: the same size limit, time limit, redirect policy and error messages | `src/server/fetch.cpp` |
| GPU memory | the WDDM share of the GPU (dedicated) plus borrowed Windows RAM (shared), counted with PDH counters; a placement check that the device block stayed in the share | one unified pool. The share is the `cudaMemGetInfo` total (123.2 GiB on a 128 GB Spark), used memory comes from `cudaMemGetInfo`, and the placement check says `n/a`: nothing can spill | `src/gpu/device.cpp`, `src/gpu/counters.cpp`, `src/gpu/arena.cpp` |
| Fast cores | `GetSystemCpuSetInformation` efficiency classes | `/sys/devices/system/cpu/cpu*/cpu_capacity`: the launch thread is pinned to the highest-capacity cores (`pthread_setaffinity_np`) at nice -5 | `src/gpu/device.cpp` |
| Power | power gate (display off, suspend), keep-awake, QoS | not needed on a desktop machine: no-ops | `src/gpu/gpu.h`, `src/gpu/device.cpp` |
| Free RAM check | `GlobalMemoryStatusEx` | `/proc/meminfo` `MemAvailable` | `src/engine/core.cpp` |
| SHA-256 (dense_w4 side file) | BCrypt | OpenSSL EVP | `src/engine/core.cpp` |
| Clocks, random | `QueryPerformanceCounter`, `BCryptGenRandom` | `clock_gettime(CLOCK_MONOTONIC)`, `getrandom` | `src/server/util.cpp` |
| Program folder | `GetModuleFileNameW` | `std::filesystem::read_symlink("/proc/self/exe")` | `src/server/main.cpp`, `src/engine/run.cpp` |
| Ctrl+C | console control handler | `sigwait` on SIGINT / SIGTERM in the main thread | `src/server/main.cpp` |

## Two compiler differences that change results

Both were found by the tests (`tests/json`), and both are fixed so that Linux computes what Windows computes:

- **`char` is signed with MSVC**, also on Arm64, and unsigned with GCC on aarch64. The build passes `-fsigned-char`,
  for host code and for CUDA's host compiler.
- **`std::from_chars` for doubles:** for out-of-range values MSVC stores ±inf or 0 and returns `result_out_of_range`;
  libstdc++ returns the same error but leaves the value alone. `src/json/parse.cpp` fills the value in with `strtod`
  in that case (`#ifndef _MSC_VER`). Before the fix, 24,407 JSON checks failed.

## Build flags

The root `CMakeLists.txt` keeps the MSVC flags under `if(MSVC)`, unchanged. Its `else()` branch gives GCC the same
intent:
- `-O2`, no RTTI, `-mcpu=native`, so build on the machine that runs it;
- `-fsigned-char`;
- `-Wall` as warnings. GCC warns about other things than `/W4`, and the port changes no shared code to please it.

Link-time optimisation stays off, because nvcc's device-link step does not take GCC's LTO objects.

The Win32 import libraries (`ws2_32`, `pdh`, `dxgi`, `powrprof`, `advapi32`, `bcrypt`, `synchronization`, `winhttp`)
are linked under `if(WIN32)`. Linux links OpenSSL and libcurl instead.

The HTTP tests (`tests/net` with `net_tests`, `tests/server` with `server_tests` and its `fetch` section) run on Linux
too. Their own clients keep the Winsock names through `linux/test_net.h`; what has no such name gets an `#ifndef _WIN32`
branch: `curl` for `curl.exe` (`/bin/sh -c` with a pipe, `posix_spawn`, `poll` for the time limit), `/tmp` for the
temporary files, `mmap` / `mprotect` guard pages and a `SIGSEGV` handler for the parser fuzz, `/proc` and `getrusage`
for the load and memory figures, `errno` 98 / 13 where Windows reports 10048 / 10013 for a port in use. Without
`CAP_SYS_NICE` (a container's default) `net_tests` runs at normal priority and says so.

## Keeping both platforms building

- Put new Win32 calls in a file that already has a Linux branch, or add the Linux side in the same change. The Linux
  build fails on any `windows.h` name it does not know: `linux/win32_min.h` deliberately holds only what is used.
- In `CMakeLists.txt`, link Windows libraries inside `if(WIN32)`, not as bare names.
- Code that differs in meaning between compilers (signedness of `char`, `long` being 32 bits on Windows and 64 on
  Linux, `wchar_t` being 2 bytes on Windows and 4 on Linux) has to state its type. The port found `char` and
  `from_chars`; `long` and `wchar_t` are only used in Windows branches today.
- Build both: `build.cmd main all` on Windows; `linux/build.sh main all` in the container on Linux (README). The tests
  are the same programs on both, run with `linux/run-tests.sh` on Linux.

## CI

`.github/workflows/build.yml` builds both platforms on every push and pull request to `main`, and on demand, on
GitHub's hosted Arm runners (free for public repositories). Compile and link only: the runners have no N1X or GB10, so
the tests still run on the machine.

- **`windows`** (windows-11-arm): MSVC Arm64 from the runner's Visual Studio, `/W4 /WX` as in `CMakeLists.txt`.
  - CUDA comes from NVIDIA's windows-arm64 redistributable archives (nvcc, cudart, crt, nvvm, cccl, nvrtc), checked
    against the sha256 in NVIDIA's manifest and cached between runs.
  - `cmake` + Ninja, Release, all components.
- **`linux`** (ubuntu-24.04-arm): builds the `linux/Dockerfile` image, then `linux/build.sh ci all` in it.

A run takes 7-15 minutes.

**Moving to another CUDA version:** change `CUDA_VERSION` in the workflow, which also names the redistributable
manifest `redistrib_<version>.json`. Change the base image tag in `linux/Dockerfile` (`nvidia/cuda:<version>-devel-…`)
to the same version; the `linux` job checks that the two agree. On Windows, also install that toolkit for
`build.cmd`.

## Test results on Linux

Measured 2026-12-18 on one DGX Spark (DGX OS, driver 620.73.04, CUDA 13.5.1, GCC 15).
- **All 44 test programs pass,** the HTTP tests (`net_tests`, `server_tests` with its fetch section) included. That
  includes every forward test: reference, golden, the 439-token greedy match, window, drafted, prompt/cache/parallel
  identity and think.
- **The kernel and forward fixtures and the goldens need RadixArk's checkpoint,** the development checkpoint they were
  made with. On NVIDIA's checkpoint `forward_tests golden` reaches 98.88 % of safe steps against its 99.5 % bound.
- **`media_tests` needs FFmpeg 8.1:** its goldens are bit-exact hashes, and FFmpeg 8.0.1 decodes the clip differently.
- **`kern_draft_tests` passes 50 runs of 50** (and 10 of 10 with `CUDA_LAUNCH_BLOCKING=1`), with no Xid. It used to
  fail in about two runs of three, with Xid 31 faults: the test filled its kernels' inputs with `cudaMemcpy` from
  pageable memory, which a non-blocking stream does not wait for. Its copies now go on the test's own stream.
