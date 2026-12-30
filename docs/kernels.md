# Where kernels come from

The server comes with one kernel, the default. Every other kernel is made, released and updated in a repository of its
own, and [`kernels.json`](../kernels.json) in this repository lists them. The installer and the Nibbler app read that
list, show what runs on the computer at hand, and download what the user chooses. A new kernel, or a new version of one,
needs no new server: only a new line in the list.

A kernel is a program and can do whatever its user can. That is why the list has a checksum for every file: what is
installed is what was looked at when the entry was made. A kernel that is not on the list can be installed too, from its
archive or folder and by name only (`-AddKernel`, `--add-kernel`), and the user is told that nobody here has seen it.

## The list

```json
{
  "format": 1,
  "default": "mymodel",
  "kernels": [
    {
      "name": "mymodel",
      "repository": "https://github.com/you/Nibbler-Kernel-Nvidia-My-Model-30B",
      "releases": [
        {
          "version": "1.0.0",
          "interface": 1,
          "commit": "0123456789abcdef0123456789abcdef01234567",
          "model": {"format": 1, "kernel": "mymodel", "title": "My Model 30B"},
          "packages": {
            "win-arm64": {"url": "https://.../Nibbler-Kernel-mymodel-1.0.0-win-arm64.zip", "size": 14680064, "sha256": "..."}
          }
        }
      ]
    }
  ]
}
```

| | |
| --- | --- |
| `default` | the kernel in the server's own package, on the platforms it is made for. On the others the package has none |
| `name` | `Kernel::name`, and the kernel's folder in an installation |
| `releases` | the newest first: one for each `interface` there are servers for |
| `interface` | `NIB_API`: a server loads only kernels made for its own |
| `commit` | what the release was built from, and what the server was tested with |
| `model` | the release's whole `model.json` ([write-a-kernel.md](write-a-kernel.md)): title, license, size, memory, graphics cards |
| `packages` | an archive for each platform. `url` begins with `https://` (`http://` only for this computer, for tests) |

**The release for a computer** is the first one whose `interface` is the server's and that has a package for the
platform. A kernel without one is not offered; neither is one whose `model` names graphics cards, and none the computer
has. Readers pass over fields they do not know, and do not use a list with another `format`.

**Which list.** The current one is `https://raw.githubusercontent.com/HelgeMagnusKeck/Nibbler/main/kernels.json`.
Without a connection the copy that came with the server is used. The variable `NIBBLER_KERNEL_LIST` names another list,
an address (`https://`, or `http://` for this computer) or a file, and then only that one is used.

## Graphics cards

A kernel is written for the graphics cards of one maker. `gpus` in its `model.json` names them, each as
`<maker>:<architecture>` in lower case:

| | |
| --- | --- |
| `nvidia:12.1` | the compute capability, as `nvidia-smi --query-gpu=compute_cap` prints it |
| `amd:gfx1151` | AMD's name of the architecture |

Without `gpus`, or with an empty list, a model runs on every computer, with or without a card. A part of a model may have
`gpus` too, when not every card needs it. The keys of `memory_on` are among the model's `gpus`: what it needs on that card,
where this is not what `memory` says. How the installer finds a computer's cards is in
[installation.md](installation.md#graphics-cards).

## The archive of a kernel

`Nibbler-Kernel-<name>-<version>-<platform>.zip`, for Linux `.tar.gz`, holds one folder with the kernel's name:

```
<name>/kernel.dll or kernel.so
<name>/model.json          where the model can be had
<name>/package.json        {"name": "nibbler-kernel", "kernel", "version", "commit", "interface", "platform"}
<name>/LICENSE
<name>/NOTICES.md          code by others in the kernel, where there is any
```

The same folder lies in `bin/kernels/` of an installation. What is installed, and in which version, is read from its
`package.json`; a kernel somebody put there by hand may have none.

## What happens to kernels in an installation

- **Installing**: choosing a model installs its kernel first. The archive is downloaded and its checksum compared; then
  the server loads the kernel once, alone, to see whether it fits.
- **Updating the server** brings the kernels on the list to their newest release for the new server. One that cannot be
  had now stays as it is. If it does not fit the new server, its model cannot be used until the kernel is updated, and
  the installer says so. A newer version is never replaced by an older one, neither the list's nor the package's.
- **Updating a kernel** alone needs no new server (`-UpdateKernels`, `--update-kernels`).
- **Removing a kernel** takes its models out of the settings. The model's files stay unless the user wants them gone too.
  The default kernel, named in the installation's own `package.json`, belongs to the server and cannot be removed.
- **Kernels that are not on the list** are never changed. A kernel from elsewhere cannot have the name of one on the
  list.

## Releasing a kernel

In a work tree of the server with the kernel in `kernels/<folder>`, on each platform the kernel is made for:

```
build.cmd release                                   with NIBBLER_CMAKE_ARGS=-DNIBBLER_RELEASE=ON in the environment
python tools/package.py build/release/bin --kernel mymodel
```

This makes the archive in `dist/`. When all platforms' archives are together:

```
python tools/kernel_list.py add dist/Nibbler-Kernel-mymodel-1.0.0-*
```

checks them and writes the entry; a kernel that is not on the list yet also needs `--repository <address>`. The archives
are expected in the release `v<version>` of the kernel's repository; `--url` names another place. After that comes the
pull request with the new `kernels.json`. `python tools/kernel_list.py check --online` downloads every archive of the
list and compares it.

## Building kernels of the list

```
python tools/get_kernels.py mymodel                 or: all
```

clones a kernel's repository into `kernels/`, at the commit the server was tested with; `--latest` takes the newest one.
Every folder there with a `CMakeLists.txt` is built.
