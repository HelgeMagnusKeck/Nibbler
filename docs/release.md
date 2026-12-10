# Release checklist

How a Nibbler release is made. Steps 1-3 run on the build machine and publish nothing. Step 4 publishes and is done
only when the owner decides to publish.

## 1. Build and package

```powershell
pwsh -File tools\release\build-release.ps1     # build\relbuild\bin\nibbler.exe: NIBBLER_RELEASE, no private strings
pwsh -File tools\release\package.ps1 -Version 0.1.0 -SideFile <path to dense-nvfp4.safetensors>
```

`package.ps1` makes `build\release\Nibbler-<version>-win-arm64.zip` and `SHA256SUMS`. It refuses to zip when:
- the exe imports the Visual C++ runtime;
- the exe or a text file holds a private string;
- the side file does not match `installer\models.json`.

## 2. Test the zip

- Unpack it into a new folder and run `Install Nibbler.cmd -Source <models folder> -Link`.
- Start Nibbler from the Start Menu.
- Run `speed-test.ps1 -Quick` against it.
- Uninstall.

## 3. The public tree

```powershell
pwsh -File tools\release\export.ps1 -Out <empty folder>
```

It writes the tracked files with this machine's paths replaced and `tests\text\golden.bin` rebuilt, and fails if a
private string is left. The private strings come from the machine at run time: the user name, git's email and its
domain, LAN addresses.

## 4. Publish (only on the owner's decision)

- **GitHub:**
  - Run `gh auth login`; the owner does this.
  - Make a new public repository from the exported tree, with fresh history: one commit per release. The author is
    the owner's name with the GitHub noreply address, never a work address.
  - Make a release with the zip and `SHA256SUMS`.
- **Hugging Face:**
  - The owner creates a write token.
  - Make a model repository for the side file. It holds:
    - `dense-nvfp4.safetensors`;
    - its two manifests from the side file's folder, `dense-nvfp4.manifest.json` and `calib/corpus.manifest.json`
      (both hold relative names only);
    - the model card `installer\hf\README.md`.
  - Push with git + git-lfs.
- **Then:**
  - Add the side file's Hugging Face URL and pinned commit to `installer\models.json`.
  - Drop the bundled side file from `package.ps1`.
  - Package again.
- **Licenses:**
  - The checkpoint (`RadixArk/Qwen4-35B-A3B-NVFP4`) and the drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`) are
    Apache-2.0. The installer downloads them from their own repositories; they are never re-hosted.
  - `THIRD-PARTY-NOTICES.md` carries their notice.
