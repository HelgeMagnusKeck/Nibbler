# third_party - code by others that is compiled in

Each in a folder of its own, unchanged, with its license; compiled in one source file of ours with its warnings silenced
there.

| File | What | Version | License | Compiled in |
|---|---|---|---|---|
| `stb/stb_image.h` | image decoder; JPEG, PNG, BMP and GIF are used | v2.34, github.com/nothings/stb, commit 1da9ade1e66195252114f5da497f244704a6c58d, sha256 dfc2aadda6295f67f677587773f25e5bf8c8ad427ed0db7c518525c91e72e020 | MIT or public domain (the end of the file) | `server/media/stb_image.cpp` |

Used, but not here and not shipped with the server:

- FFmpeg: `ffmpeg` and `ffprobe` from PATH, run as programs of their own, for videos and for pictures stb_image does not
  read. Never linked. Without them such files are refused.
- libcurl, Linux only: the system's library, linked dynamically, for downloads. Windows uses WinHTTP.
