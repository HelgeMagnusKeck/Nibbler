# Installation and package

The archive people download is a build with an installer. `installer/windows/INSTALL.txt` and
`installer/linux/INSTALL.txt` are the instructions in it; this page is about how it works.

## An installation

`%LOCALAPPDATA%\Nibbler` on Windows, `~/.local/share/nibbler` on Linux, or the folder of `-Root`
(`--root`) or of the variable `NIBBLER_SERVER_ROOT`:

```
bin/nibbler(.exe)                     the server
bin/kernels/<name>/                   the installed kernels, each as in its archive (kernels.md)
settings.json                         the server's settings (settings.md), and nothing else
install, uninstall, start-nibbler, stop-nibbler     .ps1 and .cmd on Windows, .sh on Linux
installer/                            what those scripts share
package.json                          version, platform, kernel interface, and the default kernel
kernels.json                          the list of kernels as it was when the package was made
models/<folder>/                      downloaded model files, one folder for each part of a model
models/.verified.json                 their checksums, with the size and time the files had then
store/                                saved conversations
logs/server.log                       the messages of the running server; server.1.log those of the one before
```

The scripts and other programs may both change an installation. What they agree on is this layout, `settings.json`, and
how the server is started and stopped: `nibbler --settings settings.json`, and the event or signal in
[settings.md](settings.md). A script stops only processes whose program is the one in this folder.

## What the installer does

The first lines of `install.ps1` and `install.sh` name the options. The two are written the same way in each system's
own language; on Linux `models.py` does what concerns JSON, with the system's Python.

1. It checks the package (`SHA256SUMS`, the platform, whether the server runs) and the computer (graphics cards, memory,
   disk).
2. It makes the plan and prints it. A kernel that is not here is downloaded for this already, into the temporary folder:
   the server loads it there, and what it says about its options is part of the plan. A dry run ends here.
3. It downloads what a new model needs. A file grows as `<name>.part`; it gets its name when its checksum is right. A run
   that breaks off is continued by the next one.
4. It stops the server if it runs, unless requests are being answered; copies the program and the kernels; completes the
   model files; writes `settings.json`, if there is something to change; and starts the server again.

- **Kernels** come from the list ([kernels.md](kernels.md)), which is read only when a run needs it: for the question about
  models, for a model whose kernel is not here, for `-Models all`, for an update, and for `-AddKernel`. The question shows
  the models that run on this computer, and the others with the reason in a line each. `-Force` leaves the graphics card
  out of it.
- **An update** leaves `settings.json` as it is, to the byte. Only a new model, `-Port`, `-DefaultModel`, `-ModelDir` and
  `-RemoveKernel` change it. The kernels of the list are updated with the server, by the question about models, and by
  `-UpdateKernels`; no other run touches a kernel it was not asked about.
- **Model files a user has** are used where they are. Beside the folder named with `-ModelDir` the installer also looks
  for the model's other parts, under the names in `model.json`. It never writes outside its own folder.
- **A kernel from elsewhere** is installed only when `-AddKernel` names its archive or folder. An archive with a checksum
  of the list is one of the list. For any other the user is warned and asked, and then the server loads it once alone, to
  see whether it fits: loading a kernel runs its code.
- **`-RemoveKernel`** removes a kernel and its model's entries in the settings. With `-RemoveModels` the files that its
  `model.json` names in `models/` go too, except those another kernel or model uses.
- **The uninstaller** removes everything but `models/`; with `-RemoveModels` also the files that a `model.json` names there
  or that the installer downloaded.

## Graphics cards

A model names the cards it runs on as `<maker>:<architecture>` ([kernels.md](kernels.md#graphics-cards)). `gpus.ps1` and
`gpus.py` find those of the computer, NVIDIA's first:

| | Windows | Linux |
| --- | --- | --- |
| NVIDIA | `nvidia-smi`: compute capability and memory | the same |
| NVIDIA, when that says nothing | the display adapters in the registry | the display devices in `/sys/bus/pci/devices` |
| AMD | the display adapters in the registry; a table has the architecture for each device id | `/sys/class/kfd/kfd/topology`, where the system's own driver says it |

- A model is offered when it names one of the computer's cards, or none at all. When it names several, the first of the
  computer's list counts: for the memory it needs (`memory_on`) and for the parts that not every card needs.
- A model that names only other cards is refused; `-Force` installs it all the same.
- The architecture of an NVIDIA card whose driver does not answer is not known, nor that of an AMD card that is not in the
  table. A model for cards of that maker, when it names no other card of the computer, is offered with a sentence that it
  is not known whether it runs here. `memory` counts for it then, not `memory_on`, and it gets all its parts.
- When no card is found, nothing is refused either: the installer says that it does not know.
- A model for an NVIDIA card is also refused, before anything is downloaded, when the driver is older than the kernels
  need: `NVIDIA_DRIVER` in `gpus.py`, `$NvidiaDriver` in `gpus.ps1`.
- Cards of other makers are passed over.

`NIBBLER_GPU` stands in for the computer's cards in tests: `nvidia:12.1,65536,621.47` with the memory in MiB and the
driver, which can be missing, several joined with `;`, or `none`. `amd:,512` is a card of unknown architecture.

## Settings of the earlier installations

Up to version 0.4 there was a server for each model, with a folder and a form of settings of its own. When there is no
`settings.json` yet, the installer reads theirs:

| | |
| --- | --- |
| the model | becomes an entry of `models`, with its options under the names of its kernel; its files stay where they are |
| port, address, key, trusted pages, image downloads, limits of thinking | go to the top level, from the installation used last; its model becomes `defaultModel` |
| saved conversations | are not taken over |
| everything without an option today | is listed, with the reason |

The kernel such a model needs is downloaded. If it cannot be had, or the old settings do not name the model's folder, which
is not downloaded again unasked, the installer prints the command that takes the model over; it works later too.
`-NoConvert` leaves all of it out.

`installer/earlier-settings.json` has the names of the settings then and now; both installers and the app read it. The
earlier installations in other folders are not changed.

### In the same folder

The server for Qwen4-35B-A3B had the folder this one has. There the installer makes an update of it: it takes over the
settings as above, stops the running server, removes the program files that have no successor, and starts this one on the
same port. The model files stay in `models/` under the same names, or in the folder the settings name; they are checked, and
nothing is downloaded again. A start at sign-in, or the service on Linux, goes on with this server, and so do shortcuts on
the desktop.

- The installer also knows the earlier server by its `settings.json`, when `package.json` is missing or this server's
  package was unpacked over it. That file names no model in `models` and has settings only the earlier server had, such as
  `modelDir` or `ctx`.
- The earlier settings are kept as `settings.earlier.json`. To go back, remove `settings.json`, give this file its name
  again, and run the installer of the earlier version.
- When the settings cannot be taken over, nothing is changed and the earlier server stays as it is. `-NoConvert` installs
  this one without them.
- Conversations the earlier server saved on the disk stay in their folder and are not read. It can be deleted.

## The package

```
build.cmd release                       with NIBBLER_CMAKE_ARGS=-DNIBBLER_RELEASE=ON in the environment
python tools/package.py build/release/bin
```

makes `dist/Nibbler-<version>-<platform>.zip` (`.tar.gz` on Linux, made on Linux). Its content is the
installation above without `settings.json`, `models/`, `store/` and `logs/`, and with `SHA256SUMS`. The one kernel in it is
the default of `kernels.json`; on a platform that one is not made for there is none. The archives of the other kernels are
made with `--kernel` ([kernels.md](kernels.md#releasing-a-kernel)). The tool stops when

- the server or a kernel needs a library that is not part of the system, a newer glibc than 2.39, or has a search path of
  its own; those of a GPU's driver are for a kernel to load at run time;
- a program or a text holds a path of the computer it was built on, or the user's name in one;
- the default kernel or its `model.json` is missing, or the `model.json` is incomplete, writes a graphics card wrongly or
  does not name the platform;
- the list of kernels is not well-formed;
- the server in the finished archive does not start, or does not find the kernel in it.
