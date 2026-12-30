# The full fake kernel

A kernel without a GPU and without weights that has every ability of the interface, each in its smallest honest form.
It is for two readers: the author of a kernel who looks up how an ability is done, and the server's tests, which tell
its model in the user's message what to do. To begin a kernel, copy `kernels/fake`; it has only what a kernel must have.

```
nibbler --model kernels/fake_full/model
```

## What the model does

It repeats the last user message. Lines of that message that begin with `!` and a small letter are commands instead;
other lines are then ignored, and an unknown command is an error. After the result of a tool it repeats the result.
A prompt that is a plain text is read the same way.

| Command | The model |
| --- | --- |
| `!say TEXT` | writes the text; a second `!say` right behind it begins a new line |
| `!raw TEXT` | writes the text, control tokens by name: `!raw [call]name=add[args]{` |
| `!repeat TOKEN N` | writes a token N times |
| `!junk` | writes tokens that fit no grammar: `]~[user]~[` |
| `!call NAME {json}` | calls a tool; two lines are two calls; without arguments `{}` |
| `!think TEXT` | thinks this, control tokens by name |
| `!think-long N`, `!think-repeat TOKEN N` | thinks N tokens, different or all the same |
| `!prompt` | writes the prompt as the front rendered it |
| `!request` | writes the request's fields as the engine got them, as JSON |
| `!describe` | writes what it saw, a line for each: `1: picture 64x48 #ff0000`, `2: video 32x32 #010203 #101010` |
| `!slow MS` | from here on every round takes at least this long, for all requests |
| `!fail` | the request ends here with `failed` |
| `!hang` | the round does not end: after 300 ms every request fails, and the engine refuses new ones until it is closed |

The thinking commands do nothing when the request's `reasoning_effort` (or `--effort`) is `none`. A demanded call
(`tool_choice`) takes the arguments of the first `!call`, and what would have come before the call is dropped.

Two more things to provoke: a picture exactly 13 pixels wide has no memory (`Fault::busy`), and a request with a field
whose ability is off is refused with `Fault::broken`, since the server knows from the plan that it must not send it.

## Options

`--without grammar,trim` switches abilities off, `--without all` every one; the names are those in `Abilities`.
`--opens-thinking` leaves the thinking to the model: it opens one where the message has a thinking command.
`--load-ms`, `--load-fail "sentence"` and `--memory-mib` shape the start, `--round-ms` the speed; `--shout`, `--effort`
and `--system-file` change replies. The last one has a real path, `--effort` is a choice.

## Where to look

| File | Shows |
| --- | --- |
| `kernel.cpp` | the descriptor, the plan, opening and its failure |
| `settings.h`, `.cpp` | a table with every kind of option, one check of them for front, plan and engine; `probe` |
| `front.h`, `.cpp` | a vocabulary, a chat format with tools, thinking, forced calls (`after_thinking`, `grammar_writes_calls`), `CallFormat` with JSON arguments, pictures in a prompt |
| `parser.h`, `.cpp` | every event, calls that begin in the prompt, calls that are cut off or broken |
| `media.h`, `.cpp` | counting a picture's tokens from its size, reading frames, `Fault::busy` |
| `script.h`, `.cpp` | the commands; no real kernel needs this |
| `cache.h`, `.cpp` | a conversation cache: the longest common beginning, `cache_salt`, `trim` |
| `engine.h`, `.cpp` | the rest, see below |

| In `engine.cpp` | Shows |
| --- | --- |
| `submit`, `check`, `follow` | checking a request, copying what must outlive the call, continuing behind `Request::more` |
| `written` | all that follows a token: stops, `one_call`, the thinking's limits and the wrap-up, where a grammar begins and ends |
| `choose` | a grammar's masks: the wanted token if it is allowed, else one that brings the reply to an end |
| `propose` | drafts, from `prediction` too; the grammar goes ahead with them and is taken back |
| `deliver` | probabilities |
| `prepare` | looking at pictures, and remembering what was seen |
| `admit`, `read_some`, `end` | the queue, reading in steps with `progress`, the cache, the `Finish` |
| `give_up` | the end after a round that never ends |
| `status`, `extras`, `routes` | what can be asked while it runs |
| the constructor and destructor | keeping something in `Start::store`; ending the thread |

`tests/fake` tests all of it through the kernel file.
