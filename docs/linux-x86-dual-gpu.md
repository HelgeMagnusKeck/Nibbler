# Desktop GPUs on x86-64 Linux (Blackwell & Ada, Solo or Dual-GPU)

Upstream Nibbler runs on one unified-memory chip, the RTX / DGX Spark. This branch (`feat/x86-blackwell-ada`, rebased on
0.4.16) adds x86-64 Linux support for discrete desktop NVIDIA GPUs — **Blackwell (`sm_120`)** and **Ada Lovelace
(`sm_89`)**, running **solo on one card** or **split across two cards** at runtime:

- **Solo Blackwell (`sm_120`):** e.g., RTX 5090 (32 GB, pure VRAM) or RTX 5060 Ti (16 GB, with `NIBBLER_HOST_EXPERTS`).
- **Solo Ada (`sm_89`):** e.g., RTX 4090 (24 GB, pure VRAM with `NIBBLER_COMPACT_LOAD=1`, ~21.3 GiB used) or smaller
  Ada cards with `NIBBLER_HOST_EXPERTS`.
- **Dual-GPU PP=2 (`NIBBLER_PEER_GPU`):** any pair of Blackwell + Ada, Blackwell + Blackwell, or Ada + Ada (tested live
  on RTX 5060 Ti 16 GB + RTX 4060 8 GB, 100% pure VRAM).

**It adds no weights of its own.** It runs the same published files as upstream (`README.md`, "The model files"):
NVIDIA's checkpoint, RadixArk's DFlash 2 drafter and Helge Keck's `dense-nvfp4.safetensors`.

## Quick setup matrix

Solo vs. dual-GPU, GPU selection, layer split, and host-RAM expert offload are all **runtime environment variables**.
Only the primary card's GPU architecture (`sm_120` vs. `sm_89`) is chosen at build time:

| Setup | Build flags | Runtime env vars | Notes |
| --- | --- | --- | --- |
| **Solo RTX 5090 / ≥24 GB Blackwell** | `-DCMAKE_CUDA_ARCHITECTURES=120a-real` `-DNIBBLER_SMS=170` *(match card SMs)* | `NIBBLER_DEVICE=0` `NIBBLER_COMPACT_LOAD=1` *(optional on 32 GB)* | Pure upstream `sm_120` kernels, no plugins needed; `--kv-on-demand` and multi-slot joint reads work |
| **Solo 16 GB RTX 5060 Ti** | `-DCMAKE_CUDA_ARCHITECTURES=120a-real` `-DNIBBLER_SMS=36` + `sm120_compat` plugin | `NIBBLER_DEVICE=0` `NIBBLER_COMPACT_LOAD=1` `NIBBLER_HOST_EXPERTS=18` | Parks 18 expert layers in pinned RAM to fit 16 GB VRAM |
| **Solo RTX 4090 (24 GB Ada)** | `-DNIBBLER_SM89=ON` `-DNIBBLER_SMS=128` | `NIBBLER_DEVICE=0` `NIBBLER_COMPACT_LOAD=1` | ~21.3 GiB VRAM total (100% pure VRAM, ~2+ GiB free for KV8 + graphs); no plugins needed |
| **Solo 8–16 GB Ada (e.g. RTX 4060)** | `-DNIBBLER_SM89=ON` `-DNIBBLER_SMS=24` *(match card SMs)* | `NIBBLER_DEVICE=0` `NIBBLER_COMPACT_LOAD=1` `NIBBLER_HOST_EXPERTS=37` *(8 GB)* | Verified live on 8 GB RTX 4060 (6.27 GiB VRAM, DFlash 2 4.83 tok/round) |
| **Dual Blackwell + Ada (5060 Ti 16 GB + 4060 8 GB)** | Default `120a-real` (`-DNIBBLER_SMS=36`) + `sm120_compat` & `sm89` plugins | `NIBBLER_DEVICE=1 NIBBLER_PEER_GPU=0 NIBBLER_SPLIT_LAYER=26 NIBBLER_COMPACT_LOAD=1 NIBBLER_HOST_EXPERTS=0` | 100% pure VRAM across both cards (~15.1 GiB + ~7.3 GiB) |
| **Dual Blackwell + Blackwell (50 + 50)** | Default `120a-real` + `sm120_compat` plugin | `NIBBLER_DEVICE=0 NIBBLER_PEER_GPU=1 NIBBLER_SPLIT_LAYER=<L>` `NIBBLER_COMPACT_LOAD=1` | Peer automatically loads `libnibbler_kern_sm120_compat.so` |
| **Dual Ada + Ada (40 + 40)** | `-DNIBBLER_SM89=ON` + `sm89` plugin | `NIBBLER_DEVICE=0 NIBBLER_PEER_GPU=1 NIBBLER_SPLIT_LAYER=<L>` `NIBBLER_COMPACT_LOAD=1` | Peer automatically loads `libnibbler_kern_sm89.so` |

*(Pass `-DCMAKE_CXX_FLAGS=-DNIBBLER_SMS=<N> -DCMAKE_CUDA_FLAGS=-DNIBBLER_SMS=<N>` to set `NIBBLER_SMS` for your primary
card's SM count; a smaller `NIBBLER_SMS` also runs safely on larger cards, just with fewer concurrent CTAs.)*

## What changed

- **x86-64 host:** CMake x86-64 host flags (`-march=native`), SSSE3 JSON scanner (instead of NEON), Linux SHA-256,
  SSE4.2 CRC32C for the disk KV cache (`--kv-disk-dir`), and discrete GPU detection.
- **Ada (`sm_89`) & small-SM Blackwell (`sm_120`) kernels:** Ada has no 4-bit tensor-core instructions or `sm_90+`
  clusters/PDL, so `src/kern_compat/sm89/` provides full Ada kernels (`hc`, `ple`, `prod`, `k8`, `mx8`, `sc5`, `gdn`,
  `qsa`, `moe`, `head`, `head2`, and `draft` with single-CTA selection and 4-bit hot screen). `src/kern_compat/sm120/`
  adapts `hc`, `ple`, and `moe` for <48-SM Blackwell cards (e.g. 36-SM RTX 5060 Ti). `-DNIBBLER_SM89=ON` compiles the
  Ada kernels directly into `nibbler` for a native Ada primary build; for dual-GPU builds, plugins load at runtime.
  Upstream `src/kern/` files stay unchanged.
- **Dual-GPU pipeline parallelism (PP=2):** layers `split_layer..39` run on `NIBBLER_PEER_GPU`, crossing between cards
  through pinned system memory inside CUDA graphs. Host-tier KV paging (`host_pages`), exact-repeat snapshots
  (`end_save`), and `--kv-disk-dir` persistence split and reassemble layers across both GPUs.
- **Compact loading (`NIBBLER_COMPACT_LOAD=1`):** stages BF16 dense/drafter weights and raw expert scales in pinned RAM,
  packs only the compacted NVFP4/K8/sc5 tensors into VRAM, and releases the ~5–6 GiB of host staging before serving.
  This trims total VRAM to ~21.3–22.0 GiB so Qwen4-35B-A3B + DFlash 2 fits pure-VRAM on a single 24 GB card (e.g. RTX
  4090) or a 16 GB + 8 GB pair.

## Speed & verification

### Dual-GPU (RTX 5060 Ti 16 GB + RTX 4060 8 GB, 100% pure VRAM)

One request at a time, exact mode (Ultra mode off):

| Workload | First two-GPU version (0.4.13) | With compact loading (0.4.13) |
| --- | ---: | ---: |
| Prose | 103.5 tok/s | 191.6 tok/s |
| New code | 184.8 tok/s | 352.1 tok/s |
| Rewriting a file | 380.1 tok/s | 916.1 tok/s |
| Copying text word for word | 467.6 tok/s | 1,290.2 tok/s |
| Reading a 4,720-token prompt | 3,109 tok/s | 3,252 tok/s |

The second column also has wide copy rounds (`--copy-wide 64`) and the approximate output head
(`NIBBLER_HEAD_APPROX=128`) on, which the memory saved made room for.

Verified on `v0.4.16` (2026-12-26):
- **Dual-GPU (`5060 Ti + 4060`):** cold coding completion `328.1 tok/s`, exact-repeat resume `1,109.1 tok/s`
  (bit-identical), `--kv-disk-dir` save/reload (`0.16 GB` in `0.10 s` / `0.01 s`, post-restart `326.8 tok/s` exact
  match), plus `server_tests` (4,703 checks) and 8 CPU engine suites (0 failures).
- **Solo Ada (`-DNIBBLER_SM89=ON` on 8 GB RTX 4060 with `NIBBLER_HOST_EXPERTS=37`):** booted real Qwen4-35B-A3B +
  DFlash 2 in `6.27 GiB` VRAM, captured all CUDA graphs (`0.59 s`), and generated exact Python code at `4.83 tok/round`
  (23/36 drafts kept) — validating the native `sm_89` codepath for 24 GB RTX 4090 cards (where `NIBBLER_HOST_EXPERTS=0`
  keeps all 40 layers in VRAM).

## Limits

- **Answer quality has not been measured on this setup.** The accuracy figures and the quality gate in `README.md` are
  upstream's, from the Spark chip. The kernels for both architectures were tested; the full quality gate has not been
  run on them.
- On `NIBBLER_PEER_GPU` (dual-GPU): `--kv-on-demand` (VMM) and multi-slot joint prompt chunks are disabled.
- On `NIBBLER_SM89=ON` (Ada primary): `--head3` (3-bit head screen), `--prompt-k4x2`/`--prompt-k4x1`, and multi-slot
  joint prompt chunks are disabled (Ada uses the 4-bit NVFP4 hot draft screen and FP16/BF16 MoE prompt path).

## Build and run

Needs CUDA 13.3, GCC 14, CMake 3.28, and ~28 GB of free RAM during load. Model files follow `installer/models.json`
under one folder (`qwen4-nvfp4`, `dflash2`, `w4`).

### 1. Blackwell primary (solo 50-series or dual 50+40 / 50+50)

```bash
export PATH=/usr/local/cuda-13.3/bin:$PATH

# Kernel plugins (needed for <48-SM Blackwell primary or any dual-GPU setup)
cmake -S src/kern_compat -B build/x86-plugins -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14
cmake --build build/x86-plugins -j "$(nproc)" --target nibbler_kern_sm120_compat nibbler_kern_sm89

# Server (set NIBBLER_SMS to your primary card's SM count: 36 for 5060 Ti, 170 for 5090)
cmake -S . -B build/x86-sm120a -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=120a-real \
      -DCMAKE_CXX_FLAGS=-DNIBBLER_SMS=36 -DCMAKE_CUDA_FLAGS=-DNIBBLER_SMS=36 \
      -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14
cmake --build build/x86-sm120a -j "$(nproc)" --target nibbler

cp build/x86-plugins/libnibbler_kern_*.so build/x86-sm120a/bin/

# Dual-GPU example (GPU 1 = RTX 5060 Ti, GPU 0 = RTX 4060):
CUDA_DEVICE_ORDER=PCI_BUS_ID NIBBLER_DEVICE=1 NIBBLER_PEER_GPU=0 NIBBLER_SPLIT_LAYER=26 \
NIBBLER_COMPACT_LOAD=1 NIBBLER_HOST_EXPERTS=0 NIBBLER_HEADROOM_MIB=64 \
build/x86-sm120a/bin/nibbler --models ~/nibbler-models --port 8080 --no-vision \
      --slots 1 --ctx 65536 --kv-gib 0.78 --kv8 --snapshots 16 --copy-corpus 64 \
      --prompt-chunk 1024 --copy-wide 64

# Solo 5090 example (omit NIBBLER_PEER_GPU):
CUDA_DEVICE_ORDER=PCI_BUS_ID NIBBLER_DEVICE=0 NIBBLER_COMPACT_LOAD=1 \
build/x86-sm120a/bin/nibbler --models ~/nibbler-models --port 8080 --no-vision \
      --slots 4 --ctx 131072 --kv-gib 6 --kv8 --snapshots 16
```

### 2. Ada primary (solo 40-series like RTX 4090, or dual 40+40)

```bash
export PATH=/usr/local/cuda-13.3/bin:$PATH

# Native Ada server (set NIBBLER_SMS to your primary card's SM count: 128 for 4090, 24 for 4060)
cmake -S . -B build/x86-sm89 -DCMAKE_BUILD_TYPE=Release \
      -DNIBBLER_SM89=ON \
      -DCMAKE_CXX_FLAGS=-DNIBBLER_SMS=128 -DCMAKE_CUDA_FLAGS=-DNIBBLER_SMS=128 \
      -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14
cmake --build build/x86-sm89 -j "$(nproc)" --target nibbler

# Solo 24 GB RTX 4090 (100% pure VRAM):
CUDA_DEVICE_ORDER=PCI_BUS_ID NIBBLER_DEVICE=0 NIBBLER_COMPACT_LOAD=1 \
NIBBLER_HOST_EXPERTS=0 NIBBLER_HEADROOM_MIB=64 \
build/x86-sm89/bin/nibbler --models ~/nibbler-models --port 8080 --no-vision \
      --slots 1 --ctx 65536 --kv-gib 1.5 --kv8 --snapshots 16 --copy-corpus 64 \
      --prompt-chunk 1024 --copy-wide 64
```

*(For dual 40+40, also build `nibbler_kern_sm89` from `src/kern_compat`, copy `libnibbler_kern_sm89.so` into
`build/x86-sm89/bin/`, and pass `NIBBLER_PEER_GPU` + `NIBBLER_SPLIT_LAYER`.)*

### Environment variables

| Variable | What it sets |
| --- | --- |
| `NIBBLER_DEVICE` | Primary GPU index (pair with `CUDA_DEVICE_ORDER=PCI_BUS_ID` to match `nvidia-smi`) |
| `NIBBLER_PEER_GPU` | Second GPU index; unset runs solo on `NIBBLER_DEVICE` |
| `NIBBLER_SPLIT_LAYER` | First layer placed on `NIBBLER_PEER_GPU` (default `26`) |
| `NIBBLER_COMPACT_LOAD` | `1` stages dense/drafter weights in RAM and packs only the compacted form into VRAM |
| `NIBBLER_HOST_EXPERTS` | Number of routed expert layers (`0..L0-1`) kept in pinned system RAM (for smaller VRAM cards) |
| `NIBBLER_HEADROOM_MIB` | GPU memory headroom to leave free on the primary GPU, in MiB |
