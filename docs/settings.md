# Settings

The server is started in one of two ways.

```
nibbler --model <folder> [options of the server and of the model's kernel]
nibbler --settings <file> [options of the server]
```

The first serves one model. If it cannot be loaded, the server ends with exit code 1. The second serves all models of
the file; one that cannot be loaded is shown as failed, and the others work.

`nibbler --help` lists every option, those of each installed kernel too. `--plan` prints what the models would need, as
JSON, without touching the GPU; its exit code is 1 if one of them could not be loaded.

## The file

```json
{
  "port": 8080,
  "defaultModel": "qwen4",
  "models": [
    {"name": "qwen4", "dir": "D:/Models/Qwen4-35B", "options": {"context": 262144, "slots": 4}},
    {"name": "small", "dir": "D:/Models/Small", "kernel": "fake"}
  ]
}
```

- Every option of the server can stand in it, under the name in the table below. An argument of the command line wins
  over the file; a list on the command line takes the place of the file's.
- **`models`**: `dir` is the model's folder. `name` is what clients call it; without it the kernel's own name. `kernel`
  is only needed when several can load the folder. `options` are the kernel's, under the name of the command line
  (`round-ms`) or its key (`roundMs`). `keepLoaded: true` protects a model from being unloaded for another one;
  `unloadAfterS` unloads it when it had no request for so many seconds.
- A wrong name or value of the server's ends the start with a sentence that says where it is. A wrong option of a kernel
  concerns only its model: that one is shown as failed, with the sentence.

## Arguments without a place in the file

| Argument | Meaning |
| --- | --- |
| `--model <folder>` | serve this one model; the options of its kernel can follow |
| `--alias <name>` | its name for the clients; without it the kernel's name for it |
| `--kernel <name>` | the kernel to use, when several can load it |
| `--settings <file>` | the file above |
| `--plan` | print what the models would need, as JSON, and end; what a server that runs on the same port holds counts as free |
| `--describe` | print the installed kernels and their options, as JSON (`GET /api/kernels` in [http-api.md](http-api.md)), and end |
| `--version`, `--help` | print it for people, and end |

## The server's options

| Argument | In the file | Meaning | Default |
| --- | --- | --- | --- |
| `--host` | `host` | the address to listen on; `0.0.0.0` for the whole network | `127.0.0.1` |
| `--port` | `port` | 0 takes a free one, which the log names | 8080 |
| `--api-key` | `apiKey` | requests must carry this key | none |
| `--allowed-host` | `allowedHosts` (a list) | a name clients may use for this computer | |
| `--trusted-origin` | `trustedOrigins` (a list) | a web page that may use the server, or `*` | |
| `--kernels` | `kernels` | the folder of the kernel files | `kernels` beside the program |
| `--store` | `store` | the folder for saved conversations, one below it for each model | in the user's data folder |
| `--default-model` | `defaultModel` | the model for requests that name none | the first |
| `--unknown-model` | `unknownModel` | `default` or `error`: what an unknown model name gets | `default` |
| `--switch-on-request` | `switchOnRequest` | a request for a model that is not loaded loads it | on |
| `--load-at-start` | `loadAtStart` | load the default model when the server starts | on |
| `--side-by-side` | `sideBySide` | a model is loaded beside the others where the memory holds them, instead of in their place | off |
| `--free-ram-gib` | `freeRamGib` | GiB of system memory that must stay free then | 8 |
| `--keep-display-on` | `keepDisplayOn` | Windows, NVIDIA GPUs: the display stays on while a model works and for two minutes after; [below](#the-display) | on |
| `--image-fetch` | `imageFetch` | get pictures and videos that a request names by URL | on |
| `--image-fetch-private` | `imageFetchPrivate` | also from addresses of the local network | off |
| `--answer-room` | `answerRoom` | tokens of a reply that thinking must leave for the answer; -1: a quarter | -1 |
| `--thinking-loop` | `thinkingLoop` | equal tokens in a row that end a thinking; 0: never | 256 |

A switch is turned off with `--no-<name>` or `off` as its value.

## The display

On Windows a kernel for NVIDIA GPUs keeps the computer from going to sleep for as long as the server runs, and the
display from turning off while its model works: while it loads, answers, and for two minutes after. Then the times of
the power plan hold again. A display that is off when a request comes stays off.

The reason is a fault seen on computers with an RTX Spark: Windows stopped with the bug check 0x19C when the display was
to turn on again under a working GPU. Where that does not happen, and the display should follow the power plan also under a
server that is always busy (an OLED panel), `--no-keep-display-on` or `"keepDisplayOn": false` leaves it alone.

## Stopping

Ctrl+C, SIGTERM, or on Windows the event `Local\nibbler-stop-<process id>`. The requests that run or wait end with an
error that says so, a kernel that saves conversations saves them, and the exit code is 0. A model that is being loaded is
loaded to its end first; a second Ctrl+C ends the program at once.
