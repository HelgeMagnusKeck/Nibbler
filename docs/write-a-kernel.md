# Writing a kernel

A kernel is a folder under `kernels/` with a `CMakeLists.txt`. Copy `kernels/fake`: it is complete, runs without a GPU,
and has every part a kernel must have, in its smallest form. `kernels/fake_full` has everything a kernel *can* have;
its README says which file shows which ability. [kernel-interface.md](kernel-interface.md) is the contract.
[port-a-model.md](port-a-model.md) is the whole way from a published model to a fast kernel, each step with its proof.

## 1. The folder

```cmake
# kernels/mymodel/CMakeLists.txt, for an NVIDIA GPU
nibbler_needs_cuda()                        # left out where there is no CUDA toolkit
set(CMAKE_CUDA_ARCHITECTURES 121a)          # before the first target: the GPUs this kernel is built for
include_directories(${CMAKE_CURRENT_SOURCE_DIR})
nibbler_kernel(mymodel
    SOURCES kernel.cpp front.cpp engine.cpp rounds.cu
    LIBRARIES nib_json nib_text nib_nvidia)
```

`build.cmd main kernels=mymodel` (`build.sh` on Linux) builds the server and this kernel; with `kernel_mymodel` behind it
only the kernel. Only kernels for NVIDIA GPUs need the CUDA toolkit; one for other GPUs finds its own tools in its
`CMakeLists.txt`.
The folder's name is that of the build; what users read is `Kernel::name`, and the two need not be equal. The result is
`build/main/bin/kernels/mymodel/kernel.dll`; that one file, put into the `kernels` folder of an installed server with
the same `NIB_API`, is all a user needs.

A larger kernel has libraries of its own (`add_library(mymodel_attention ...)`): names of targets start with the
kernel's name, because all kernels share one build. On Linux everything is compiled position independent, and only
`nibbler_kernel` is visible from outside.

## 2. The descriptor, `kernel.cpp`

Name and version, the options, the GPU, `probe`, `plan` and the two functions that open the front and the engine.

`gpu` says whose GPUs the kernel uses and how one is started: `.gpu = &nibbler::gpu::kNvidia` for NVIDIA's. For another
maker's it is a `Gpu` of the kernel's own, with functions that start the GPU or find it started, tell the free memory, and
tell what the loaded models hold of it. `runs_on` then looks at the GPU it is given. A kernel that needs none, like the
example, leaves both out.

`probe` looks at `config.json` and says in a sentence why a folder is not its model: that sentence is what a user reads
when no kernel can load the folder. At this point `nibbler --help` and `nibbler --version` show the kernel.

## 3. The front

The tokenizer, the chat format, the parser. `sdk/text` has the byte-pair encoder, UTF-8 repair and the stream that holds
back half characters; `sdk/json` reads the request. Compare the token ids with those of the model's reference
implementation over many conversations before going on: everything that comes later is measured against them.

## 4. The engine

One thread, a queue, slots, rounds. The order that worked for the kernels here:

1. read the weights and check one layer against the reference;
2. read a prompt and check the first token;
3. write tokens one at a time: the slow, right version, which every later one is compared with;
4. several requests at once;
5. everything that makes it fast, one step at a time, each with the same tokens as before.

For NVIDIA GPUs `sdk/nvidia` has what does not depend on a model:

| Header | Has |
| --- | --- |
| `device.h` | `kNvidia` for the descriptor; `attach()`: the facts of the device; `check()` and `NIBBLER_CUDA` for errors; memory counters; the core for the launch thread |
| `arena.h` | one block of device memory for everything, pinned memory, and a check where both landed |
| `vmm.h` | a range of addresses that gets memory only where it is used |
| `stream.h` | streams, graphs captured once, the word the last kernel writes and the host spins on, timers |
| `kernels.cuh`, `philox.cuh` | the device side of those, and random numbers from a counter |

A server loads and unloads models all day, in one process. Three things to look for in an engine:

- **What outlives the engine.** A static variable that keeps a buffer, a graph or a table from the first load points to
  freed memory in the second. Everything an engine takes belongs to an object that ends with it.
- **What ends the process.** No `exit` and no message on the console: a failed start is a `Result` whose sentence tells
  the user what to do, and the server goes on with its other models.
- **What runs without a request.** Threads that spin, clocks that are held up, files that are read ahead: an idle engine
  uses neither processor nor GPU.

**Beside other models.** An engine that takes turns ([kernel-interface.md](kernel-interface.md#the-gpu)) can stay loaded
while another one works. It holds the turn as long as it has work, passes it on after every round and every part of a
prompt, and gives it back before it sleeps. It costs nanoseconds, and nothing when no other model is loaded. While `wanted()` is true, prompts are best read
in shorter parts: a part is as long as the other model's reader has to wait.

## 5. Tests

A kernel's tests live in its own `tests/` folder. What each needs: the front against stored token ids, the engine's
replies against stored replies at temperature 0, and the same replies when several requests run at once. A test program
that uses an NVIDIA GPU starts it with `nibbler::gpu::start()`. It can load the finished kernel file through the server's
`KernelFile`, as `tests/fake` does, and so test what the server will see. A test is a program that prints what it has
checked and exits with 0 or 1.

One test every kernel should have: open the engine, write, close it, and again, three times in one process, with the same
tokens each time and no GPU memory left behind. The kernels here call it `reopen`. With `tests/server/switching.py` the
same is tried through the server and with other models in between, and `tests/server/together.py` has two models loaded at
once.

### Larger examples

`python tools/get_kernels.py all` fetches them into `kernels/`.

| Kernel | Look here for |
| --- | --- |
| [qwen4](https://github.com/HelgeMagnusKeck/Nibbler-Kernel-Nvidia-Qwen4-35B-A3B) | a cache of conversations in one pool, speculative decoding, grammars on the GPU, pictures and videos |
| [nano5](https://github.com/HelgeMagnusKeck/Nibbler-Kernel-Nvidia-NemoChonk-Nano-95B-A7B) | drafts from the model's own draft layer, weights partly in the computer's memory, pictures |
| [cascade3](https://github.com/HelgeMagnusKeck/Nibbler-Kernel-Nvidia-Nemotron-Labs-Cascade-3-30B-A3B) | one source for two kinds of computers; a model larger than the GPU's memory, with experts on the processor's cores |

## 6. The files for the installer

Two files in the kernel's folder are copied beside the kernel file by the build. The server does not read them.

**`NOTICES.md`** names code by others in the kernel, with its license. Without such code there is none.

**`model.json`** says where the model can be had, so that an installer can offer it. A kernel without it can be used with
`-ModelDir`, but not be on the list of kernels ([kernels.md](kernels.md)).

```json
{
  "format": 1,
  "kernel": "mymodel",
  "title": "My Model 30B",
  "about": "One or two sentences for somebody who chooses a model.",
  "license": {"name": "Apache License 2.0", "url": "https://..."},
  "gpus": ["nvidia:12.1"],
  "platforms": ["win-arm64", "linux-arm64"],
  "memory": {"gpu_gib": 28, "ram_gib": 28},
  "options": {"context": 196608},
  "parts": [
    {"name": "model", "title": "The model", "about": "...", "folder": "mymodel", "required": true, "option": "", "file": "",
     "files": [{"name": "config.json", "size": 2072, "sha256": "...", "repo": "owner/name", "commit": "...", "path": "config.json"}]},
    {"name": "drafter", "title": "The drafter", "about": "...", "folder": "mymodel-drafter", "required": false,
     "recommended": true, "option": "drafter", "file": "", "files": []}
  ]
}
```

| | |
| --- | --- |
| `kernel` | `Kernel::name` |
| `gpus`, `platforms` | where the model runs. A GPU is `<maker>:<architecture>`: `nvidia:12.1` is the compute capability, as `nvidia-smi --query-gpu=compute_cap` prints it, `amd:gfx1151` AMD's name of the architecture. Without `gpus` it runs on every computer. A part may have them too, when not every computer needs it |
| `memory` | what the model needs with its usual options, roughly: an installer warns before a download. `memory_on`, by GPU, where they differ |
| `options` | what a new installation sets beside the kernel's defaults, by their keys |
| `parts` | the first is the model. `folder` is its place below `models/`: a plain name no other kernel uses |
| `option` | the kernel's option that gets the part's folder, or, with `file`, that file in it. Empty for the model itself |
| `recommended` | an optional part that is installed unless the user says no |
| `with`, `without` | options that are set when an optional part is installed, or when it is not |
| `license` of a part | where it is another one than the model's |
| `files` | from `https://huggingface.co/<repo>/resolve/<commit>/<path>`. `sha256_also` lists sums of other versions that are as good |

## A repository of its own

A kernel lives in its own repository, cloned into `kernels/` of the server's for building. Its includes start at its own
root, so the folder's name does not matter. It needs from the server's repository only `sdk/` and `cmake/`. Its
`LICENSE` goes into its archive.

[kernels.md](kernels.md) says how it is released and how it gets onto the list, where the installer and the Nibbler app
offer it. Without that, people install it from its archive with `-AddKernel`.
