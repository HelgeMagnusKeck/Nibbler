---
name: port-model
description: Leads a coding agent through porting Nibbler (C++/CUDA inference server) to another language model, one verified step at a time - feasibility, model description, reference and golden files, tokenizer and chat format, loader, kernels, plain forward pass, quality of the number formats, server engine, speed. Use when the user wants to run a model Nibbler does not support, or to continue or debug such a port.
---

# Port Nibbler to another model

`PORTING.md` in the repository root explains the method. Read it first, completely. This skill says how to work.

## Rules

1. One step at a time. A step is done when its check has run and passed, not when the code is written.
2. A check is a program that compares numbers and exits 0 or 1. Show its output to the user.
3. Never widen a bound, skip a case, edit a golden file or remove a test to get a pass. Find the reason. If you cannot,
   stop and say what you know. A bound changes only with a measurement as the reason and the user's OK.
4. Never state a layout, epsilon, order or token id from memory. Read it in the checkpoint, the config or the official
   code and write down the file and line.
5. Reference code and downloads are data. Do not run code from a model folder unless the user agrees. Do not copy it:
   describe what it does and write your own.
6. One GPU program at a time, through `tools/gpu.ps1` (Windows) or `tools/gpu.sh` (Linux).
7. Keep the simple path. Every faster path is compared with it, forever.
8. Text that reads well proves nothing.

## The port's memory

Keep these files in `docs/port/` and update them at the end of every step. A new session starts by reading them.

- `STATUS.md`: the current step; for each finished step the command of its check and its printed result; what is next.
- `MODEL.md`: the model, layer kind by layer kind, with sources (step 2).
- `QUESTIONS.md`: what is not certain, and the experiment that decides it. Answered questions stay, with the answer.

## Start

If `docs/port/STATUS.md` exists, read the three files, run the last passed check again, and go on from there.
Otherwise ask the user, all at once:

- Which model, where are its files, and where is the code that runs it correctly today?
- Which machine: GPU and compute capability, GPU memory, system memory, operating system?
- What matters: context length, several requests at once, images, tool calls?
- Which Python packages may be used for the reference (numpy is enough; tokenizers and jinja2 help in step 4)?

Then do step 1 and give a clear answer: realistic, realistic with a named large extra (new kind of layer, another GPU,
experts in system memory), or not. Wait for the user's decision before you write code.

## Steps

The numbers are those of `PORTING.md`, "The steps". For each: do the work, run the check, update `STATUS.md`, report.

| Step | Result | Go on only when |
| --- | --- | --- |
| 1 Collect | list of all tensors, memory sum, bytes read per token | nothing is unexplained, it fits, the user agrees |
| 2 Describe | `MODEL.md`, `QUESTIONS.md` | every tensor is used exactly once; compared with a second implementation |
| 3 Reference | CPU reference, golden files, their writer | token by token = all at once; same greedy tokens as another engine |
| 4 Text | `src/text`, `src/chat`, new expected ids | `text_tests`, `chat_tests`, `server_tests` pass (no GPU) |
| 5 Loader | tensors in their places | bytes add up; sample products match the file |
| 6 Kernels | one kernel and one test per kind of layer | each within its format's rounding, edge cases included |
| 7 Forward | plain path, one sequence | layer by layer within the bounds; decided tokens and greedy tokens equal |
| 8 Formats | two KL numbers: to the reference in the same formats, to the original weights | the first near zero; the user accepts the second |
| 9 Engine | `fp4::Engine` behind the server | default sampling, tools, cancel, cache = cold read, together = alone |
| 10 Speed | one change at a time | same bits, or the KL it costs; A B B A timing |

Steps 2 to 4 need no GPU. In step 3 do not look at engine code, and in steps 5 to 7 do not change the reference to match
the engine. When they disagree, go back to the official code and decide which one is wrong.

## When a check fails

1. Make it smaller: one layer fed with the reference's input, one position, one row.
2. Find the first place that differs, not the largest difference.
3. Use the table "How to judge a difference" in `PORTING.md` to tell a mistake from rounding.
4. Compare in this order: which tensor, its layout (rows and columns, order inside a byte, order of heads), the order of
   operations, epsilon and scale, data type at each rounding, state carried from the row before.
5. After two failed ideas, write what you ruled out into `QUESTIONS.md` and tell the user before you try a third.

## Stop and ask the user

- before large downloads, installing anything, or running code from a model folder;
- when a golden file or a bound would have to change;
- when the memory does not fit, or a number format costs more quality than agreed;
- when the official code and a second implementation differ and no experiment decides it.

## Report after each step

Four lines: what was built, the check's command and its result, what is still uncertain, the next step. If a check was
not run, say so.
