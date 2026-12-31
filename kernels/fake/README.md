# The fake kernel

A complete kernel without a GPU and without weights. Its model repeats the last user message, word by word, and can
think before it does. The server's tests run on it, and it is the example to copy for a new kernel: every part a kernel
must have is here in its smallest form.

| File | What it is |
| --- | --- |
| `kernel.cpp` | the descriptor: name, options, which folders it can load, what a start needs |
| `front.h`, `front.cpp` | the text side: a built-in vocabulary, the chat format, the reader of replies |
| `engine.h`, `engine.cpp` | the engine: slots, a queue, a thread that runs rounds |
| `model/config.json` | a model folder it can load |

Start a server with it:

```
nibbler --model kernels/fake/model
```
