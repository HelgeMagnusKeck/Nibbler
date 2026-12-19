# Nibbler on Linux (NVIDIA DGX Spark)

The Linux version is the same server for the NVIDIA DGX Spark: the GB10 chip has the GPU and the cores of the N1X
laptops Nibbler was written for, and DGX OS (Ubuntu 24.04, aarch64) in place of Windows. The kernels, the model code,
the APIs and the settings are the same; only the calls into the system differ.

**Status.** There is no DGX Spark where Nibbler is developed. The Linux version is built and tested in WSL 2 on the
Windows laptop, whose GPU CUDA sees from Linux. Nothing on this page was run on a DGX Spark, and no speed was
measured on one: the numbers in the README are the laptop's, under Windows. If you have a DGX Spark:
[Testing Nibbler on a DGX Spark](linux-spark-tests.md) takes you through a first run and says what to send back.

Text and pictures work as on Windows (the same answers, bit for bit, in WSL); video does with FFmpeg (see
[Video](#video)).

## Requirements

- **An NVIDIA DGX Spark** (GB10: compute capability 12.1, aarch64) with **DGX OS 7** (Ubuntu 24.04) and its NVIDIA
  driver. `nvidia-smi` must work and name a GPU with compute capability 12.1. The program is built with CUDA 13.5;
  the installer warns when the driver names an older CUDA.
- **128 GB of memory.** Linux and the GPU take their memory from the same 128 GB, so there is no GPU memory share to
  set, as there is on Windows. The memory must be free when the server starts: `start-nibbler.sh --plan` prints
  what a start would take and whether it fits now.
- **50 GB of free disk space**, and the internet for the 45 GB model download.
- **bash, curl, sha256sum, python3** (standard library only) and **systemd**: all part of DGX OS. Nothing is
  installed system-wide, nothing needs `sudo`, and there is no Docker image.
- The program needs glibc and the system's `libcurl.so.4` (package `libcurl4t64`, which `curl` brings), and the
  driver's `libcuda.so.1`. The C++ runtime and CUDA's own runtime are linked in.

## Install

Download `Nibbler-<version>-linux-arm64.tar.gz` from the
[releases](https://github.com/HelgeMagnusKeck/Nibbler/releases), then:

```bash
tar -xzf Nibbler-<version>-linux-arm64.tar.gz
cd Nibbler-<version>-linux-arm64
./install.sh
```

`install.sh` installs for the current user, into `~/.local/share/nibbler` (or `$XDG_DATA_HOME/nibbler`):

- It checks the machine first and says how to fix what is missing: aarch64, the GPU and its driver (`nvidia-smi`),
  the C library the program was built for, its shared libraries, the memory, the disk space. Nothing is written
  before the checks pass (`--force` goes on anyway). Memory that is taken by other programs right now is a warning,
  not a stop.
- It copies the program: `bin/nibbler`, `start-nibbler.sh`, `stop-nibbler.sh`, `uninstall.sh`, `models.json`, the
  licenses, and writes `settings.json`.
- It downloads the model files of `models.json` from Hugging Face with `curl`, at the exact versions Nibbler was
  tested with, into `models/`, and checks every file's size and SHA-256. A download that stops goes on where it
  stopped when the installer runs again. The files and the two checkpoints offered are the ones the Windows
  installer takes ([README, The model files](../README.md#the-model-files)).
- It writes a systemd user service, `~/.config/systemd/user/nibbler.service`, and asks whether to enable it.
- At the end the installed program says what a start with the settings takes (`nibbler --plan`).

Running it again repairs or updates the installation; model files that are already right are kept, and not hashed
again (`--verify` hashes them again).

| Option | What it does |
| --- | --- |
| `--target <folder>` | install somewhere else |
| `--source <folder>` | take the model files from a folder instead of downloading them. They are found by file name, in subfolders and behind symbolic links (a Hugging Face cache), and checked by SHA-256; what the folder lacks is downloaded. `--link` makes hard links instead of copies when the folder is on the same file system |
| `--model-dir <folder>` | keep the checkpoint (43.7 GB of the 45) in a folder of your own. Files it holds are checked and used where they are, nothing is copied; missing ones are downloaded into it; a copy in the install folder is removed. Nothing else in the folder is deleted, and a folder with other `*.safetensors` files is refused, because the server would load them too. Kept in `settings.json` (`"modelDir"`). `--no-model-dir` goes back to the install folder |
| `--checkpoint nvidia\|radixark` | which checkpoint; without it an installation keeps the one it has, and a new one takes NVIDIA's |
| `--port <n>` | the server's port, kept in `settings.json` |
| `--autostart`, `--no-autostart` | enable or disable the service without being asked |
| `--unattended` | ask nothing, take the defaults |
| `--verify` | hash every model file again |
| `--force` | install even when a check fails |

`NIBBLER_HF_BASE` names another host than `https://huggingface.co` for the downloads (the tests use it).

## Use

```bash
~/.local/share/nibbler/start-nibbler.sh             # in this terminal; Ctrl+C stops it
~/.local/share/nibbler/start-nibbler.sh --service   # in the background, as the systemd user service
~/.local/share/nibbler/stop-nibbler.sh              # stops either; --force also when requests are running
~/.local/share/nibbler/start-nibbler.sh --plan      # what a start would take; starts nothing
```

The server listens on `http://127.0.0.1:8085`: the APIs, the model id and the dashboard are those of the
[README](../README.md#api-compatibility).

**Settings** are in `settings.json` in the install folder, with the same keys as on Windows: `port`, `ctx`, `slots`,
`listen` (`0.0.0.0` for the local network, then also set `apiKey`), `apiKey`, and the optional ones the comment at
the top of `start-nibbler.sh` lists. `start-nibbler.sh` turns them into the server's options exactly as
`start-nibbler.ps1` does; `start-nibbler.sh --print-only` shows the command line. Options for `nibbler` itself can
follow `--`: `start-nibbler.sh -- --kv8`. Settings apply at the next start.

**The service.** `start-nibbler.sh --service` runs `systemctl --user start nibbler.service` and waits until the
server answers. The service starts `start-nibbler.sh`, which reads `settings.json` and replaces itself with
`bin/nibbler`. Its output is in the journal: `journalctl --user -u nibbler.service -f`. After a crash systemd starts
it again; after an error at start (a missing model file, too little memory, the port in use) it does not. The
installer writes the file again each time it runs, so changes of your own belong in a drop-in
(`systemctl --user edit nibbler.service`): environment variables such as `NIBBLER_PROMPT_K8`, a proxy, or a `PATH`
with FFmpeg.

**Start by itself.** Enabled (`install.sh --autostart`, or "yes" when the installer asks), the service starts with
your user session, at login. A user's services stop when the user's last session ends, an SSH session too. On a
machine nobody logs in to, `loginctl enable-linger` makes systemd start your services when the machine starts and
keep them running after you log out. The installer says so and does not change that setting.

**Stopping.** `nibbler` stops cleanly on SIGINT (Ctrl+C), SIGTERM (`stop-nibbler.sh`, `systemctl --user stop`) and
SIGHUP (the terminal went away): it ends the running requests and exits with 0. `stop-nibbler.sh` leaves a server
that is working on requests unless `--force` is given, sends SIGTERM, and kills the process if it has not ended after
15 s. Exit code 1 is an error at start, 2 a wrong option.

**Uninstall.** `~/.local/share/nibbler/uninstall.sh` stops the server, removes the service and the program, and asks
whether to keep the model files (kept by default; `--remove-models`, `--keep-models`). A model folder of your own is
never touched.

## Video

Video, and pictures in other formats than JPEG, PNG, BMP and GIF, need FFmpeg (`ffmpeg` and `ffprobe`) on the
server's `PATH`. It is optional and not part of Nibbler: the server runs it as a separate program when it finds it.
The installer neither checks for it nor installs it.

- Ubuntu's FFmpeg 6.1 (`sudo apt install ffmpeg`) works. Its conversion of video frames to RGB differs by up to 3
  levels from FFmpeg 8.1's, which the Windows server and the test references use.
- For the same frames as on Windows, build FFmpeg 8.1.x from source
  (`./configure --disable-autodetect --disable-doc --disable-ffplay --enable-zlib`: static, LGPL) and put its `bin`
  folder first on the server's `PATH`.
- The service does not see the `PATH` of your shell: for a folder outside the system's, add
  `Environment=PATH=<folder>:/usr/local/bin:/usr/bin:/bin` in a drop-in (`systemctl --user edit nibbler.service`).

## Build from source

On the DGX Spark, or any aarch64 Ubuntu 24.04 with the GPU:

```bash
# the toolchain: GCC 14, CMake, Ninja, libcurl's headers
sudo apt install g++-14 cmake ninja-build libcurl4-openssl-dev
# CUDA 13.5: the compiler and the headers only, from NVIDIA's apt repository
#   https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa
sudo apt install cuda-minimal-build-13-5 cuda-cccl-13-5

./build.sh main all                                  # everything; binaries in build/main/bin
./build.sh text src/text+tests/text                  # some components: binaries in build/text/bin
```

`build.sh <build name> [components] [targets]` is the twin of `build.cmd`: a build name of your own, component
folders joined with `+` (or `all`), then Ninja targets. It takes CUDA from `/usr/local/cuda-13.5` (`CUDA_DIR` names
another folder) and compiles with `g++-14` (`NIBBLER_CXX`). `NIBBLER_CMAKE_ARGS` adds cmake options.

**GPU programs run one at a time**, through `tools/gpu.sh [-t seconds] <program> [arguments]`, the twin of
`gpu.ps1`: a lock and a time limit.

**Model files for development:** `NIBBLER_MODELS` names a models folder (`qwen4-nvfp4/`, `dflash2/`, `w4/`), such as
an installation's `~/.local/share/nibbler/models`; `NIBBLER_MODEL_DIR` names a checkpoint folder that is elsewhere.
A build is started directly: `build/main/bin/nibbler --models <folder> --port 8085`.

**The installer's test** needs no GPU and no network: `bash tests/installer/linux/install_tests.sh`.

**The release package:**

```bash
tools/release/build-release.sh      # the build "relbuild": NIBBLER_RELEASE, no private strings
tools/release/package.sh            # <build root>/release/Nibbler-<version>-linux-arm64.tar.gz and SHA256SUMS
```

`package.sh` takes the version from `src/server/server.h` and the tokenizer for its smoke test from
`NIBBLER_MODEL_DIR` or `NIBBLER_MODELS` (`--tokenizer-dir`). It refuses to make the archive when:
- the program needs a shared library other than glibc's, `libcurl.so.4` and the driver's `libcuda.so.1`, or has a
  library search path of its own;
- the program or a text file holds a private string (the user names, the home folder, the host name, git's e-mail
  address and its domain, the machine's network addresses, all taken from the machine when the script runs);
- the packaged program with `--fake` does not answer `/health`, or does not end with exit code 0 on SIGTERM.

## Developing on the Windows laptop: WSL 2

The laptop's GPU is the DGX Spark's, and WSL 2 shows it to CUDA under Linux. So the Linux version is built and tested
there, in Ubuntu 24.04 (arm64), from the same work tree as the Windows build.

- **Packages:** the same as above. No NVIDIA driver package is installed in WSL: the driver is the Windows one, and
  WSL provides its `libcuda.so.1` and `nvidia-smi`.
- **Building:** `build.sh` in a work tree on a Windows drive (`/mnt/c/...`) puts its builds in
  `~/nibbler-build/<work tree's folder name>/<build name>`, because compiling into a Windows drive from WSL is
  several times slower. From PowerShell:

  ```powershell
  wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/<work tree>/build.sh <name> <components> [targets]
  ```
- **GPU programs:** Windows programs and WSL programs share the GPU, so the Windows lock is taken together with the
  Linux one. From the work tree, in PowerShell:

  ```powershell
  pwsh -File tools\gpu.ps1 -TimeoutSec 120 tools\wslgpu.cmd [env NAME=value ...] <linux program> [args]
  ```

  `wslgpu.cmd` runs `tools/gpu.sh -t 110` inside WSL; `NIBBLER_GPU_SEC` on the Windows side sets another limit.
- **Model files** are the Windows ones, seen through `/mnt/<drive>`: set `NIBBLER_MODELS` and `NIBBLER_MODEL_DIR` to
  them. Never copy or link them. Reading through `/mnt` is slow: a model load takes minutes.
- **Memory:** WSL has only the memory Windows gives it (30 GB on the laptop), and CUDA under WSL does not see what
  the Windows programs use of the GPU share. The installer's memory check fails there: `install.sh --min-ram-gb 1`
  or `--force` for a test installation.
- **Line ends and modes:** `.gitattributes` gives every text file LF. Git on Windows cannot set the executable bit
  by itself: new scripts need `git update-index --chmod=+x <file>`.

## The first run on a DGX Spark

Everything above was built and tested in WSL on the laptop. What only a real DGX Spark can show, and what to look at
the first time:

- **The driver.** DGX OS 7.6 ships driver 580 with CUDA 13.0; Nibbler is built with CUDA 13.5. NVIDIA's minor-version
  compatibility should run it (the GPU code is compiled for the chip, the CUDA runtime is linked in), as long as no
  feature newer than the driver is used. A failure shows at once in `start-nibbler.sh --plan` or at the start.
- **Memory.** The first log line of a start says `unified memory` and prints both what CUDA calls free and
  `/proc/meminfo`'s MemAvailable; the plan uses the second (CUDA counts the page cache as used there). Under WSL the
  line says `not unified`. If a Spark says `not unified`, the detection is wrong.
- **Loading.** The start's `load read path:` line should say `O_DIRECT` (the weights then leave nothing in the page
  cache). The NVMe can read about 11 GiB/s; a load should take seconds, not the minutes it takes under WSL.
- **Pinned memory.** Whether the kernel reserves a large CMA area (`CmaTotal` in `/proc/meminfo`), which pinned
  memory cannot use, and whether `O_DIRECT` reads go straight into CUDA's pinned memory (if not, the load report names
  the stand-in it took).
- **Speed.** The DGX Spark's memory runs at 8533 MT/s (273 GB/s), the laptop's at 9400 MT/s: decode, which is bound
  by memory reads, is expected to be somewhat slower there, prompt reading maybe faster (140 W against the laptop's
  45-80 W). Nothing was measured.
- **Staying awake.** A DGX Spark without a monitor, at the login screen, may suspend after about 20 minutes
  (reported by users): switch that off in the system's power settings if the server should stay reachable.
- **Building there.** DGX OS's own GCC is 13; `build.sh` needs `g++-14` (`sudo apt install g++-14`). A program built
  on the laptop runs on the Spark: the laptop's CPU features are a subset of the Spark's (same chip).

## Differences from Windows

<!-- DIFFERENCES: the orchestrator completes this section from the port's reports. -->

What a user sees:

| | Windows | Linux |
| --- | --- | --- |
| Machine | N1X laptops, Windows 11 on Arm | DGX Spark, DGX OS 7 (aarch64) |
| Package | `Nibbler-<version>-win-arm64.zip`, `Install Nibbler.cmd` | `Nibbler-<version>-linux-arm64.tar.gz`, `install.sh` |
| Install folder | `%LOCALAPPDATA%\Nibbler` | `~/.local/share/nibbler` |
| Program | `bin\nibbler.exe` | `bin/nibbler` |
| GPU memory | a share of the memory, set in the NVIDIA app; the installer checks it against the RAM left to Windows | one pool for Linux and the GPU; nothing to set |
| Downloads | BITS, else `curl.exe` | `curl` |
| Start, stop | Start Menu shortcuts; the server in a window of its own, its output also in `logs\` | `start-nibbler.sh`, `stop-nibbler.sh`; in the terminal, or as a systemd user service with its output in the journal |
| Start by itself | a shortcut in the Startup folder, at sign-in | the systemd user service, with the user session; at boot with lingering |
| Stopping | the process is ended | SIGTERM: the server ends its requests and exits with 0 |
| Nibbler App | installs, starts and configures the server | none |
| Pictures | yes | yes |
| Video | with FFmpeg 8.1 on the PATH | with FFmpeg on the PATH; Ubuntu's 6.1 gives frames that differ by up to 3 levels |
| `--model-dir`, `--source`, `--checkpoint`, `settings.json` | the same meaning on both | |
| Signals | Ctrl+C | SIGINT, SIGTERM and SIGHUP stop cleanly; a second signal ends a stop that hangs |
| Server's own host names | the computer name and its DNS name | the kernel's host name, its first label and `<label>.local` |
| Picture downloads by URL | WinHTTP: system proxy; its timer fires late (a 1.5 s limit after about 3.4 s) | libcurl: proxy from `http_proxy`, `https_proxy`, `no_proxy`; limits on time; errors without a WinHTTP twin read `libcurl error N` |
| A client that pipelines a request and then closes | not noticed until the request ends | noticed at once |
| Per-process GPU memory (dashboard) | shown | not available (it needs NVML) |

What a developer sees:

- Platform code is a pair, `#ifdef _WIN32` (the Windows code, as it was) and `#else` (Linux calls used directly), or
  a file `<name>_linux.cpp` beside the Windows one. Small shared calls are in `src/sys/linux.h`.
- GCC 14 in place of MSVC. The root sets `-fsigned-char` (MSVC's `char` is signed on Arm64, GCC's is not) and
  `-ffp-contract=off` (GCC would fuse `a*b+c` into one rounding, MSVC does not), so both compute the same.
- The system's libcurl stands in for WinHTTP (pictures and videos by URL). FFmpeg is an external program on both.
- No NVML: `gpu::process_memory()` is an error on Linux.
- Tests with stored references need the checkpoint the references were made with (RadixArk's 11 shards).

<!-- /DIFFERENCES -->
