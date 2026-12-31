<h1><img src="docs/readme/title.svg" width="1042" height="56" alt="Nibbler Server. One server for several large language models, switched by request · Windows and Linux · OpenAI and Anthropic APIs"></h1>

**One server on your own computer for several large language models. It loads the model a request asks for, and switches
between models by itself.**

**Easy setup with the [Nibbler App](https://github.com/HelgeMagnusKeck/Nibbler-App):** it installs the server, downloads the models you choose and
has a form for every setting. For Windows and Linux.

[![Qwen4-35B-A3B, NVIDIA RTX Spark, DGX Spark. The all-rounder: code, tools, pictures, video. 16,126 tokens per second reading prompts, peak (15,053 at 128K, 9,375 at 1M); 1,376 tokens per second rewriting a file (editing one: up to 629); 264 tokens per second writing new code (thinking first: up to 198); 1,122 tokens per second 32 requests at once (626 with 8)](docs/readme/qwen4.svg)](https://github.com/HelgeMagnusKeck/Nibbler-Kernel-Nvidia-Qwen4-35B-A3B)

[![Mistral 5 Nano, NVIDIA RTX Spark, DGX Spark. 95B parameters on a laptop, reads pictures. 9,823 tokens per second reading prompts, peak (8,565 at 128K, 6,134 at 1M); 617 tokens per second rewriting a file (editing one: up to 223); 126 tokens per second writing new code (thinking first: up to 125); 636 tokens per second 32 requests at once (384 with 8)](docs/readme/nano5.svg)](https://github.com/HelgeMagnusKeck/Nibbler-Kernel-Nvidia-NemoChonk-Nano-95B-A7B)

[![Nemotron Cascade-3 (preview), NVIDIA RTX Spark, DGX Spark. Reads fastest up to 64K tokens: text and tools. 21,271 tokens per second reading prompts, peak (11,527 at 128K, 2,074 at 1M); 949 tokens per second rewriting a file (editing one: up to 443); 186 tokens per second writing new code (thinking first: up to 180); 676 tokens per second 32 requests at once (392 with 8)](docs/readme/cascade3.svg)](https://github.com/HelgeMagnusKeck/Nibbler-Kernel-Nvidia-Nemotron-Labs-Cascade-3-30B-A3B)

[![Nemotron Cascade-3 (preview), Laptops with an RTX 4070, 8 GB. A 20.9 GB model on an 8 GB graphics card. 6,691 tokens per second reading prompts, peak (6,614 at 60K); 479 tokens per second rewriting a file (editing one: 515); 105 tokens per second writing new code (thinking first: 104); 0.14 s to the first token (of a short prompt)](docs/readme/cascade3-rtx4070.svg)](https://github.com/HelgeMagnusKeck/Nibbler-Kernel-Nvidia-Nemotron-Labs-Cascade-3-30B-A3B)

[![Qwen4-35B-A3B (experimental), AMD Radeon RX 6900 XT, 16 GB. On Linux, with llama.cpp and Vulkan. 1,419 tokens per second reading prompts, peak (667 at 112K); 300 tokens per second rewriting a file (a short one: 268); 144 tokens per second writing new code (thinking first: 141); 128 tokens per second 3 requests at once](docs/readme/qwen4_amd.svg)](https://github.com/HelgeMagnusKeck/Nibbler-Kernel-AMD-Qwen4-35B-A3B)

<sub>The upper three were measured on a laptop with the RTX Spark, a Surface Laptop Ultra; the DGX Spark has the same chip,
but we have not measured it. The RTX 4070 and the Radeon had tests of their own, so compare them only roughly. Every test
stands in the `BENCHMARKS.md` of each kernel.</sub>

**In practice:**

- Qwen4 reads a prompt of 128,000 tokens, about 300 pages, in nine seconds.
- In a running conversation its reply begins after 64 ms.
- With 32 requests at once it writes 1,122 tokens per second in total.
- On the same laptop it reads 1.7 to 2.0 times as fast as Basalt 0.12.0 and 5.6 to 6.6 times as fast as llama.cpp b13358.
- You can [add a kernel](#add-a-kernel) for another model without changing the server.

## How it works

Your chat app, coding agent or script talks to one address. Nibbler looks at the model's name in the request, loads that
model, and answers. Ask for another model and it changes over: nothing to stop, start or configure in between.

```
chat app  ----+                                    +--> kernel qwen4     --> Qwen4-35B-A3B
coding agent -+--> Nibbler, http://127.0.0.1:8085 -+--> kernel nano5     --> Mistral 5 Nano
your script --+    OpenAI and Anthropic APIs       +--> kernel cascade3  --> Nemotron Cascade-3
                   picks and loads the model       +--> a kernel of your own
```

- **The server** does everything a client sees: the APIs, tool calls, JSON schemas, pictures, the queue, a dashboard, and
  the change from one model to another. It contains no code of any model.
- **A kernel** runs one model: a single file with the tokenizer, the chat format and an engine written for this model and
  for the graphics cards it names. That is where the speed comes from.
- **You choose the kernels.** One is enough. Others are downloaded with their models, or you add one you wrote yourself.

It runs on Windows 11 and Linux, on Arm and on x64 processors. Which graphics cards you need depends on the kernel.

**On this page:** [How it works](#how-it-works) · [Kernels](#kernels) · [Install](#install) ·
[Connect chat apps and coding tools](#connect-chat-apps-and-coding-tools) ·
[Switching between models](#switching-between-models) · [Add a kernel](#add-a-kernel) · [Build](#build) ·
[Start it by hand](#start-it-by-hand) · [Documents](#documents)

## Kernels

| Kernel | Model | Runs on |
| --- | --- | --- |
| [qwen4](https://github.com/HelgeMagnusKeck/Nibbler-Kernel-Nvidia-Qwen4-35B-A3B), in the server's package | Qwen4-35B-A3B | RTX Spark (N1X), DGX Spark (GB10) |
| [nano5](https://github.com/HelgeMagnusKeck/Nibbler-Kernel-Nvidia-NemoChonk-Nano-95B-A7B) | Mistral 5 Nano 95B A7B | RTX Spark (N1X), DGX Spark (GB10) |
| [cascade3](https://github.com/HelgeMagnusKeck/Nibbler-Kernel-Nvidia-Nemotron-Labs-Cascade-3-30B-A3B) | Nemotron-Labs-Cascade-3 30B A3B | RTX Spark (N1X), DGX Spark (GB10), laptops with an RTX 4070 |
| [qwen4_amd](https://github.com/HelgeMagnusKeck/Nibbler-Kernel-AMD-Qwen4-35B-A3B), **experimental** | Qwen4-35B-A3B | Radeon RX 6900 XT, on Linux with an x64 processor |

Each kernel has a repository and releases of its own. The installer and the Nibbler App show those that run on your
computer, and download what you choose; [`kernels.json`](kernels.json) is their list.

## Install

**With the [Nibbler App](https://github.com/HelgeMagnusKeck/Nibbler-App):** its setup does all of this for you.

**Without it:**

1. Unpack the archive for your computer.
2. Run `install.cmd`, on Linux `./install.sh`. It asks which models you want and downloads them with their kernels, or uses
   model files you already have.
3. The server runs on `http://127.0.0.1:8085`. Open that address in a browser for the dashboard.

`INSTALL.txt` in the archive has the details, [docs/installation.md](docs/installation.md) says how it works.

**From source**, for a new installation and after every `git pull`: `python tools/install_build.py` builds the server with
its default kernel ([what that needs](#build)) and runs the installer.

**You have version 0.4 or older?** All of this is an update: the settings, the model files and a start at sign-in are taken
over, and the new server starts on the same port. The Nibbler App needs its version for this server; it offers the update
by itself. [docs/installation.md](docs/installation.md#in-the-same-folder) says what happens to what.

## Connect chat apps and coding tools

Everything that can use an OpenAI-compatible or Anthropic-compatible server works. It asks for an address, a key and a model:

| | |
| --- | --- |
| Address (*base URL*) for the OpenAI API | `http://127.0.0.1:8085/v1` |
| Address for the Anthropic API | `http://127.0.0.1:8085` |
| API key | anything, if you set none. With `"apiKey"` in `settings.json`, that key |
| Model | a name from `http://127.0.0.1:8085/v1/models`: `qwen4`, `nano5`, `cascade3` |

**Open WebUI:** in the admin settings under *Connections*, add an OpenAI connection with the address
`http://127.0.0.1:8085/v1`. All models appear in its menu. If it runs in Docker, the address is
`http://host.docker.internal:8085/v1`, and `settings.json` needs `"allowedHosts": ["host.docker.internal"]` or a key.
On Linux the server must also listen beyond this computer, as below.

**opencode:** in `~/.config/opencode/opencode.jsonc`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "nibbler/qwen4",
  "providers": {
    "nibbler": {
      "name": "Nibbler",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8085/v1" },
      "models": {
        "qwen4": { "name": "Qwen4 35B A3B" },
        "nano5": { "name": "Mistral 5 Nano" }
      }
    }
  }
}
```

**Claude Code:** set these variables before you start it. The token is your key, if you set one. The last
variable keeps its small background requests on the same model.

```
ANTHROPIC_BASE_URL=http://127.0.0.1:8085
ANTHROPIC_AUTH_TOKEN=nibbler
ANTHROPIC_MODEL=qwen4
ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4
```

**A script**, or a first test:

```
curl http://127.0.0.1:8085/v1/chat/completions -d '{"model":"qwen4","messages":[{"role":"user","content":"Hello"}]}'
```

**From another computer:** put `"host": "0.0.0.0"` and an `"apiKey"` into `settings.json`, start the server again, and use
this computer's address instead of `127.0.0.1`. [docs/http-api.md](docs/http-api.md) has every route and field.

## Switching between models

- **By the model's name.** A request for a model that is not loaded lets the running replies end, unloads the current
  model and loads the other. The request waits meanwhile, and a stream is kept open. How long it takes depends on the
  model's size and your disk.
- **No name, or an unknown one,** means the default model. So a tool with a fixed model name in it works too.
- **Two tools with two models** take turns. Neither waits forever, but every change costs a load.
- **Several models at once:** with `"sideBySide": true` a model is loaded beside the others where the memory is enough for
  them, and there is no change.

These settings are in `settings.json` in the installation's folder. They count from the next start on:

```json
{
  "port": 8085,
  "defaultModel": "qwen4",
  "sideBySide": false,
  "models": [
    {"name": "qwen4", "dir": "D:/Models/Qwen4-35B", "options": {"slots": 4}},
    {"name": "nano5", "dir": "D:/Models/Mistral-5-Nano", "unloadAfterS": 600}
  ]
}
```

[docs/settings.md](docs/settings.md) has all of them. The Nibbler App shows them as forms.

## Add a kernel

Run these in the installation's folder; on Linux `./install.sh` with `--models`, `--add-kernel` and `--model-dir`.

**One from the list.** This downloads the kernel and its model:

```
install.cmd -Models cascade3
```

**One that somebody else made,** as an archive or a folder, with the folder of its model:

```
install.cmd -AddKernel C:\Downloads\mymodel.zip -ModelDir mymodel=D:\Models\MyModel
```

A kernel is a program and can do whatever you can: add only what you trust.

**One of your own.** You need this repository and [what building needs](#build), but no change to the server:

1. Copy the example `kernels/fake` to `kernels/mymodel`, and give it its own name in `CMakeLists.txt` and `kernel.cpp`. It is
   complete, small, and needs neither a graphics card nor a download.
2. Write its two halves: the *front* (tokenizer, chat format) and the *engine*.
   [docs/write-a-kernel.md](docs/write-a-kernel.md) goes through it step by step, and
   [docs/port-a-model.md](docs/port-a-model.md) shows the whole way from a published model to a fast kernel.
3. Build and try it: `build.cmd main kernels=mymodel`, then `build\main\bin\nibbler --model D:\Models\MyModel`.
4. Add it to your installation, in that one's folder:
   `install.cmd -AddKernel <this repository>\build\main\bin\kernels\mymodel -ModelDir mymodel=D:\Models\MyModel`.

To share it, give it a repository of its own and propose it for the list, so that the installer and the app offer it to
everybody: [docs/kernels.md](docs/kernels.md#releasing-a-kernel).

## Build

| | Windows | Linux |
| --- | --- | --- |
| Compiler | Visual Studio 2022 or newer, or its Build Tools, with C++ and CMake | GCC 14, CMake 3.28, Ninja, `libcurl4-openssl-dev` |
| Tools | Git, Python 3.12 or newer | Git, Python 3.12 or newer |
| For NVIDIA GPUs | CUDA Toolkit 13.5 | CUDA Toolkit 13.0 (runs with driver 580 and newer) |
| Command | `build.cmd main` | `./build.sh main` |

The programs land in `build/main/bin`, the kernels in `build/main/bin/kernels`. This repository has only the example
kernels, and the first build fetches the default one, qwen4; `python tools/get_kernels.py nano5` fetches another of the
list, `all` every one. All that are in `kernels/` are built, or with `kernels=fake` behind the build's name only the ones
named. Without a CUDA toolkit those for NVIDIA GPUs are left out.

Videos and some picture formats need `ffmpeg` and `ffprobe` in the path when the server runs.

## Start it by hand

An installation starts its server itself. A build is started like this; without a setting its port is 8080:

```
nibbler --model <folder of the model>       one model
nibbler --settings <file>                   several models, switched by request
nibbler --model kernels/fake/model          the example: no GPU, no download
nibbler --help                              every option of the server and of each kernel
```

## Documents

| | |
| --- | --- |
| [docs/kernel-interface.md](docs/kernel-interface.md) | the contract between the server and a kernel |
| [docs/kernels.md](docs/kernels.md) | where kernels come from: the list, their archives, releasing one |
| [docs/write-a-kernel.md](docs/write-a-kernel.md) | a new kernel, step by step |
| [docs/port-a-model.md](docs/port-a-model.md) | from a published model to a finished kernel: what it takes, the order, the proofs |
| [docs/settings.md](docs/settings.md) | the settings file and the server's options |
| [docs/installation.md](docs/installation.md) | the installer, the layout of an installation, the package |
| [docs/http-api.md](docs/http-api.md) | the routes, for clients and for tools that manage the models |
| [docs/platforms.md](docs/platforms.md) | the four platforms and what differs between them |
| [docs/testing.md](docs/testing.md) | the tests and how to run them |
| [CONTRIBUTING.md](CONTRIBUTING.md) | how to take part, and the rules for changes |

MIT license.
