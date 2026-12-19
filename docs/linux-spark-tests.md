# Testing Nibbler on a DGX Spark

Nibbler's Linux version was written for the NVIDIA DGX Spark, but its developer has no DGX Spark. It was built and
tested under WSL 2 on a laptop with the same chip (the RTX Spark N1X): there everything passes, and the answers
are the same as under Windows, bit for bit. What only a real DGX Spark can show is listed below. If you have one,
this page takes you through a first run and tells you what to send back.

**Time:** about an hour, most of it the 45 GB model download. **Needs:** a DGX Spark with DGX OS 7, 50 GB of free disk
space, the internet, no `sudo`. Nothing is installed system-wide, and `uninstall.sh` removes everything again.

**Nothing is sent anywhere by itself.** You copy the outputs into a report yourself (see
[What to send back](#what-to-send-back)). Read them before you post them: the start log names folders, and so your
user name.

## 1. The machine

```bash
cat /etc/dgx-release 2>/dev/null | head -5; uname -r
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv
nvidia-smi | head -4
grep -E 'MemTotal|MemAvailable|CmaTotal|CmaFree' /proc/meminfo
free -g
```

Keep the output for the report. Before going on, stop other model servers (vLLM, Ollama, llama.cpp, TensorRT-LLM
containers): the server needs about 70 GB of the 128.

## 2. Install

Download `Nibbler-<version>-linux-arm64.tar.gz` from the [releases](https://github.com/HelgeMagnusKeck/Nibbler/releases)
(or build it yourself, see [section 8](#8-optional-build-from-source-and-run-the-test-programs)), then:

```bash
tar -xzf Nibbler-<version>-linux-arm64.tar.gz
cd Nibbler-<version>-linux-arm64
./install.sh 2>&1 | tee ~/nibbler-install.log
```

The installer checks the machine first, then downloads the model files and checks each one's SHA-256. Answer "no"
when it asks about starting Nibbler by itself (you can turn that on later). Its last lines are the server's own
memory plan (`nibbler --plan`).

**Look for:** a warning about the driver's CUDA version. Nibbler is built with CUDA 13.5; DGX OS 7 ships a driver for
CUDA 13.0. Whether that works is the most important open question: please report it either way.

## 3. What a start would take

```bash
~/.local/share/nibbler/start-nibbler.sh --plan
```

It prints JSON: what the server would put where, and whether it fits now. Starts nothing.

## 4. Start the server

```bash
~/.local/share/nibbler/start-nibbler.sh 2>&1 | tee ~/nibbler-start.log
```

Wait for the line `nibbler: engine, qwen4-35b-a3b-nibbler on http://127.0.0.1:8085`. On the laptop under Windows
that takes about 10 s; from a DGX Spark's NVMe it should be seconds too.

**Look for these lines** in the output (the report needs them):

| Line starts with | What it should say on a DGX Spark |
| --- | --- |
| `device:` | the GPU's name, cc 12.1, 48 SMs, the driver's and the runtime's CUDA versions |
| `memory:` | `unified memory: the RAM of /proc/meminfo` (and **not** `not unified`: that would be a wrong guess of Nibbler's; under WSL it is right) |
| `load ` | the load time and GB/s |
| `load read path:` | `O_DIRECT`; anything else names what stood in for it and why |
| `memory plan:` | how much it took and from where |

If the server does not start, the last 30 lines of the output are the report.

## 5. The check

In a **second terminal**, from the unpacked folder of step 2:

```bash
python3 -I spark-check.py
```

It asks the running server for code, a short answer after thinking, a description of a picture it draws itself,
a read of 4K and 32K tokens, and four answers at once, and prints one line per check. It takes about a minute and
writes the whole report to `spark-check.json`. (`--port`, `--api-key` if you changed those; `--quick` skips the
long read and the four at once.)

For comparison, the same script on the laptop with the same chip (2026-12-19, 4 slots, 64K context; the speed
drifts by about 10 % from run to run):

| Check | Laptop, Windows (1 run) | Laptop, WSL 2 (2 runs) |
| --- | --- | --- |
| write C++ (1024 tokens) | 206 tok/s | 186-198 tok/s |
| read 32K | 6,633 tok/s | 5,702-6,802 tok/s |
| four at once | 436 tok/s | 405-450 tok/s |

The DGX Spark's memory is about 9 % slower than the laptop's (273 against 301 GB/s), so writing should be a little
slower. Its power limit is higher, so reading might be faster. Nobody knows yet: that's what this test is for.

## 6. Stopping, and the service

Press **Ctrl+C** in the first terminal. The server should finish within a few seconds; the last line of
`nibbler-start.log` and `echo ${PIPESTATUS[0]}` (exit code 0 expected) go into the report. Then the background way:

```bash
~/.local/share/nibbler/start-nibbler.sh --service     # waits until the server answers
python3 -I spark-check.py --quick
~/.local/share/nibbler/stop-nibbler.sh
journalctl --user -u nibbler.service --no-pager | tail -20
```

## 7. Optional: staying awake

A DGX Spark that nobody is logged in to may suspend after about 20 minutes (reported by other users). Start the
service, leave the machine alone for half an hour, then run `python3 -I spark-check.py --quick` from another machine
through an SSH session, or locally. Did it still answer?

## 8. Optional: build from source and run the test programs

For those who want to dig deeper. It needs `sudo` for the compilers:

```bash
sudo apt install g++-14 cmake ninja-build libcurl4-openssl-dev
# CUDA 13.5's compiler and headers, from NVIDIA's repository for ubuntu2404/sbsa:
sudo apt install cuda-minimal-build-13-5 cuda-cccl-13-5
git clone https://github.com/HelgeMagnusKeck/Nibbler.git && cd Nibbler
./build.sh main all                       # about 15-30 minutes; binaries in build/main/bin
```

Then, with the model files of the installation:

```bash
export NIBBLER_MODELS=~/.local/share/nibbler/models
b=build/main/bin
for t in json_tests net_tests media_tests text_tests chat_tests server_tests; do $b/$t > $t.log 2>&1; echo "$t: exit $?"; done
tools/gpu.sh $b/probe 2048 | tee probe.log          # memory and launch speeds of this machine
tools/gpu.sh $b/gpu_basics; tools/gpu.sh $b/load_placement
tools/gpu.sh -t 300 $b/load_tensors > load_tensors.log 2>&1; echo "load_tensors: exit $?"; grep -E 'read path|load ' load_tensors.log
for t in kern_prod_tests kern_moe_tests kern_gdn_tests kern_qsa_tests kern_hc_tests kern_head_tests kern_draft_tests kern_ple_tests vision_kernels; do
  tools/gpu.sh -t 300 $b/$t > $t.log 2>&1; echo "$t: exit $?"; done
```

Every program prints what it checked and ends with exit code 0 (passed) or 1. Some tests compare with stored
references made from the other checkpoint (RadixArk's, `install.sh --checkpoint radixark`) and say so when it is
missing: those can be skipped. `probe.log` is the most interesting one: the laptop reads its GPU memory at about
282 GB/s, and a kernel launch plus wait takes 18 us.

## What to send back

Open an issue at [github.com/HelgeMagnusKeck/Nibbler/issues](https://github.com/HelgeMagnusKeck/Nibbler/issues) with
the title "DGX Spark test report" and paste:

1. The output of [section 1](#1-the-machine).
2. Anything the installer warned about (`~/nibbler-install.log`).
3. The lines of [section 4](#4-start-the-server)'s table from `~/nibbler-start.log`, or its last 30 lines if the
   server did not start.
4. The output of `spark-check.py` (its lines are enough; `spark-check.json` if you like).
5. The exit code after Ctrl+C, and whether the service started and stopped.
6. If you did them: section 7's result, and section 8's exit codes and `probe.log`.

Before you post, look for your user name, host name and network addresses in what you paste, and remove them.

Thank you!
