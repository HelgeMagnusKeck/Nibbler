# The kernel interface

The contract between the server and a kernel. The declarations with every field are in `sdk/api/kernel.h` (C++) and
`sdk/api/border.h` (plain C); this page has what holds across them. `write-a-kernel.md` shows how to begin.

## The form of a kernel

A kernel is one shared library, `kernels/<name>/kernel.dll` on Windows and `kernels/<name>/kernel.so` on Linux, that
exports one function:

```c
const NibKernel* nibbler_kernel(void);
```

The table it returns has the kernel's name, its options and all its functions. A kernel in C++ does not write the table:
it derives from `Front`, `Prompt`, `Parser` and `Engine`, fills in a `Kernel`, and `NIBBLER_KERNEL(kernel)` makes the
function. The library `nib_kernel` translates. The C table is all that crosses: the two sides may be built with
different compilers, and neither frees the other's memory.

## Versions

`NIB_API` is the interface's version. The server loads a kernel only when both have the same.

Within a version the interface can grow without breaking what exists. Every struct begins with its size as its maker
knew it. New fields are added at the end. The reader takes what both know and leaves the rest zero, and zero always
means "not said". So an older kernel runs on a newer server of the same version, and the reverse. The smallest structs
(`NibStr`, `NibIds`, `NibOut`, `NibIdsOut`, `NibError`, `NibAlternative`) have no size and never change.

A new function in the table, a changed meaning or a removed field raises the version.

## The life of a kernel

```
load ── probe ── front ─────────────────────────────── close
          │        └─ chat, encode, parser ...
          └─ gpu.start ── runs_on ── plan ── open ─ submit ... ─ close
```

| Function | When | May | May not |
| --- | --- | --- | --- |
| `probe` | any time, for any folder | read configuration files | read weights, start the GPU |
| `front` | when the server learns of a model; also while the model is not loaded | read the tokenizer | start the GPU |
| `plan` | before every start, and for `--plan` | read configuration and file sizes, ask for the free memory and add what is `freed` | start the GPU, read weights |
| `gpu->start` | before every `open`, and before another model is unloaded for this one | start the GPU, or find it started | allocate GPU memory |
| `runs_on` | after it | look at the facts it gets | |
| `gpu->memory`, `gpu->held` | once the GPU is started | ask the driver and the system | |
| `open` | after `plan` and `front`, with the same options | everything; it returns when requests can come | change how the GPU was started |
| `prepare` | before the `submit` of a prompt with pictures or videos | wait for the GPU | |
| closing an engine | when no request runs | save, wait, free | leave threads, GPU memory or pinned memory behind |

An engine can be opened again after it was closed, in the same process, with other options.

## The GPU

A kernel says whose GPUs it is for and brings the code that starts one: `Kernel::gpu`, from the SDK for NVIDIA's
([platforms.md](platforms.md#graphics-cards)). The server calls its `start` before every `open`, always from the same
thread. The first kernel starts the GPU for the process and the others find it started: all kernels for NVIDIA GPUs work in
one CUDA context, each with its own copy of the CUDA runtime. The GPU stays started when a model is unloaded.

Before it opens an engine the server asks `memory` what is free. A model that needs more than the driver would give is
refused with a sentence. With `--side-by-side` another model stays loaded only if the new one fits into what is free at
full speed. A kernel that cannot tell is loaded without these checks.

`held` is the other side: what the models that are loaded now have. A program that shows whether a model would fit asks
while another one is loaded, and that one leaves before the new one comes. So the server gives `plan` what will be free
by then in `Start::freed`, and the kernel counts it as free (`gpu::system_memory(start.freed)` for NVIDIA GPUs). Without
`held`, a loaded model of the kernel counts like any other program that uses the GPU.

`keep_display` keeps the display on, for systems where it must not turn off under a working GPU. The SDK calls it, not the
kernel: on when an engine begins to load, gets a request or a prompt to prepare, or closes, and off when nothing of that
runs any more. With `Start::display_may_sleep` it is never called. A `Gpu` without it leaves the display alone.

**No two engines may have work on the GPU at the same time.** The driver keeps no order between programs that share a
context, and work that overlaps can stop a round from ever ending. So an engine submits GPU work only between the start
of `open` and the end of closing. In between it may also work while it has no request, for example to prepare for the
next turn of a conversation; closing waits for that work.

An engine without the ability `turns` is the only one that is open: the GPU is its own all the time. With `turns` it can
be open beside engines of other kernels, and `Start::turns` says when the GPU is its own:

```cpp
Turn turn(start.turns);                            // waits for the engine's turn
while (there_is_work()) {
    run_one_round();                               // launched, and waited for
    turn.pass();                                   // another engine goes first if it is due
}                                                  // the turn ends with the object
```

- While it has work an engine keeps its turn and passes: busy engines then get the same time. One that gives the turn
  back after every unit gets one unit whenever the other one passes.
- Outside its turn an engine has nothing on the GPU, of any kind: no kernel, no copy, nothing that sleeps there.
- A unit is as long as the longest time others should have to wait. Where a unit can be made shorter at little cost,
  `wanted()` says that somebody waits or will soon.
- For work no request waits for, `Turn::if_free` takes the turn only when nobody else has it or wants it. Such an engine
  gives the turn back when `wanted()` says so, and does not wait for the next one: a request of its own may come.
- `Start::turns` is null when the engine is alone, and `Turn` does nothing then. During `open` and closing the engine has
  the turn already; it may take it again.

An engine whose round does not end must not go on: it ends its requests with `failed`, reports `Status::failed`, refuses
new requests and waits to be closed.

## Threads

- The descriptor's functions and a front's: any thread, several at once.
- A parser: one thread at a time.
- `submit`, `cancel`, `status`, `extras`, `routes`: any thread, while the engine is open. They do not wait for the GPU.
- `prepare`: any thread, while the engine is open. It returns when its work is done.
- `trim`: any thread, only while no request runs.
- A sink is called on the engine's thread, one call at a time. A sink must not block, and must not call the engine.
- A grammar's state: one thread at a time.

## Who owns what

- What a call passes is valid during the call. What must live longer says so: a request's prompt lives until its
  `done()` has returned, a front longer than its engines, the host longer than everything.
- A request's pictures and videos live until their prompt has been closed.
- A prompt may be closed after the engine that prepared it.
- Texts and spans a kernel gives out as facts, options or token bytes stay valid as long as the front (the options: as
  long as the file is loaded).
- The texts of a parser's events are valid until the parser's next call.
- A kernel holds a request's grammar by its `shared_ptr` for as long as it needs it.

## Errors

A function that can fail returns a `Result` with one English sentence: what is wrong and, where there is something, what
to do. The errors of `chat`, `prompt`, `prepare` and `submit` go to the client as they are. `Fault` says whose fault it
is, and with it the HTTP status: the request's (400, the default), nobody's, only not now (`busy`, 503), or the kernel's
(`broken`, 500). A `plan` that fails because something else has the memory or the device now says `busy`: every other
error of `plan` keeps the server from unloading a working model for this one. No exception crosses: one that reaches the
border becomes an error sentence.

## Prompts and requests

The front gets a chat request as the JSON text of an OpenAI chat completion request, whatever API the client used, and
renders it in the model's own format. It must accept fields it does not know. The prompt it returns belongs to the
kernel: the derived class can hold anything the parser and the engine want to know later (the tools, texts the reply
will probably copy from, where the parts of the conversation begin). The server sees the token ids and the few facts in
`Prompt`, and hands the same object to `parser` and `submit`.

The front answers for everything a request can say about the conversation: tools and the messages that carry their
results, an assistant's message at the end (which the reply continues or follows, as the model's format has it), and
`reasoning_effort`, also when `Facts::efforts` is empty. What it cannot render it refuses with a sentence. In
`response_format` a schema's fields stand in `json_schema` or, from the other APIs, beside `type`. A request
that names only a budget for the thinking has the effort the server made out of it, and `effort_from_budget`: a model
whose efforts do not stand for lengths ignores that effort, since the budget itself holds in any case.

A model thinks in one of two ways, and the prompt says which. `Prompt::thinking`: the prompt ends inside the thinking, and
the reply begins with it. `Prompt::may_think`: the prompt leaves it to the model, which writes `Facts::think_open` itself,
at the beginning, later, more than once or not at all. The parser reports what is true of the next token. The limits of
a thinking count its tokens from the opening one on, a demanded call comes after it, or first when there is none.

What the engine gets in `Request` has been checked: the sampling values are in their ranges, `max_tokens` fits behind the
prompt and leaves 8 tokens of the context free, for an engine that drafts ahead.

**Sampling is the engine's**, in this order: penalties, temperature, top-k, top-p, min-p, the draw. With `c` for how
often a token stands among the last `last_n` tokens (0: none of them count; those of the prompt count too), its logit `x`
changes only for `c > 0`: first to `x / repetition` if it is positive, else to `x * repetition`, then
`presence + frequency * c` is taken off. Temperature 0 takes the most likely token after the penalties.

A sink gets `progress` at least once before the first tokens, also when the whole prompt comes from the cache.

## Pictures and videos

The server gets the files, from the request or from the network, and can decode them. The kernel decides what the model
sees of them. The request that reaches `chat` names each by its number, whatever the client sent:

```json
{"type": "image_url", "image_url": {"url": "media:0"}}
{"type": "video_url", "video_url": {"url": "media:1"}}
```

and `RenderOptions::media` has the objects. In `chat` the kernel sees their size, a video's length and speed, and a hash
of the content: enough to say how many tokens each takes, so the prompt is complete. No pixel is read for it, and the
same function counts tokens for a request that never runs.

Before `submit` the server calls `Engine::prepare` on the connection's thread. There the kernel reads the frames it
wants (`Media::read`), brings them to its size, and runs its encoder. What it makes belongs to the prompt; a cache of
its own, keyed by the content's hash, saves the work when a conversation sends its pictures again.

## Tool calls and grammars

A front that knows tools renders them, opens a call the request demands (`tool_choice`), and its parser reads the calls.
For tools with `strict`, and for replies that must be JSON, the server writes a grammar and compiles it to token masks.
It needs from the kernel the ability `grammar`, the end token (`Facts::end_ids`, the first), the bytes of all tokens,
and, for tools, `Facts::calls`: the text around the parts of a call. With `RenderOptions::grammar_writes_calls` the
grammar begins the demanded call, and the front must not.

## Abilities

What an engine need not have is listed in `Abilities`, and `plan` says which of them a start with these options has. For
what is missing the server does it itself where it can, or refuses the request with a sentence. A kernel with none of
them is a complete kernel.

| Ability | The engine | Without it |
| --- | --- | --- |
| `ends_thinking` | ends a thinking that is too long or goes in circles | the server cancels and continues with a second request |
| `grammar` | asks a grammar which tokens may come next | JSON output and strict tools are refused |
| `pictures`, `videos` | reads them | refused |
| `logprobs` | reports probabilities | refused |
| `one_call` | stops after the first tool call | the server cancels |
| `routes` | records which experts each token took | the view of the experts is empty |
| `tools` | (the front) renders a request's tools and reads the calls in the reply | requests with tools are refused |
| `trim` | gives conversation memory back while it is idle | the model must be unloaded to free it |
| `turns` | works on the GPU only in its turns | it is never open beside another engine |

A turn that the model ends inside its thinking is the server's to mend, whatever the engine can do: it closes the
thinking and lets the model answer.

## What a start needs

`Need` counts GPU memory and the ordinary memory the GPU maps (`pinned`). Ordinary memory that only the CPU uses has no
field; a kernel that takes much of it says so in `detail`. An object `options` in `detail` tells what the kernel has
chosen for the options without a default, by their keys and as text (`{"options": {"readAhead": "off"}}`): programs show
it where the user has left the choice to the kernel.

## Options

A kernel's options are a table. The front, the plan and the engine of a model all get the same ones. The server reads
the command line with it, prints it in `--help`, checks values against their kind, and marks options with
`changes_output`: replies differ with them, because they trade exactness for speed or memory. Kernels here call the
length of a conversation `context` and the number of requests at once `slots`; a user who knows one kernel then knows
the next. `Option::titled` gives an option a title for the forms of programs like the App. `Option::under` puts it into
the section of a flag, without which it does nothing: forms show them together, with that flag as the section's switch.
A kernel sees only options from its table with values that fit; whether a combination is possible, `plan` says.