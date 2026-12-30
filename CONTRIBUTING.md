# Contributing

- **A new model** is a kernel in a repository of its own: [docs/write-a-kernel.md](docs/write-a-kernel.md). Nothing in
  the server has to change for it. If something does, that is a gap in the interface and worth an issue. When it is
  released, a pull request with its entry in `kernels.json` offers it to everybody: [docs/kernels.md](docs/kernels.md).
  We build it from the commit you name, try it, and compare.
- **A change to the server or the SDK**: build, run `python tests/run.py`, and say in the pull request on which of the four
  platforms you did ([docs/testing.md](docs/testing.md)). The rules that matter most:
  - The server knows no model and has no code for a GPU: that belongs in a kernel.
  - Windows and Linux do the same, and so do their two installers.
  - Host code is C++23, warnings are errors. No exception leaves a component; an error is a sentence that says what to do.
  - Comments say why. Documents change in the same commit as the code.
- **A change to the interface** (`sdk/api`) needs a reason that more than one kernel has.
- **Speed**: bring the measurement, both versions in turns in one session, with the GPU and the driver.
- **A bug**: the request that shows it, the reply, and the server's log. With a fake kernel if it shows there.

What you contribute is under the repository's MIT license.
