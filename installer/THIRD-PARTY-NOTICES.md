# Third-party notices

The server's own code is under the MIT License (LICENSE). This file names the code by others that is built into the
programs of this package, and what they use without shipping it. A kernel that contains code by others has a
`NOTICES.md` beside its file in `bin/kernels/<name>/`; the licenses of the models are named in the `model.json` there.

## stb_image, built into the server

- Decodes JPEG, PNG, BMP and GIF pictures. https://github.com/nothings/stb, `stb_image.h` v2.34, commit
  1da9ade1e66195252114f5da497f244704a6c58d, unchanged.
- License: MIT or public domain, whichever one prefers. The server uses it under the MIT License:

```
Copyright (c) 2017 Sean Barrett
Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## NVIDIA CUDA runtime, built into the kernels for NVIDIA GPUs

- The static CUDA runtime library of the CUDA Toolkit, which NVIDIA allows to be distributed with programs built with
  it: https://docs.nvidia.com/cuda/eula/index.html. The server program itself contains nothing of it; the kernel that
  comes with the server does, where there is one in `bin/kernels/`.

## Used, not included

- **The NVIDIA driver**, which kernels for NVIDIA GPUs need.
- **FFmpeg**: `ffmpeg` and `ffprobe` run as programs of their own when they are in the path, for videos and for pictures
  stb_image does not read. The one you install has its own license: https://ffmpeg.org/legal.html.
- **libcurl**, on Linux: the system's library, for pictures and videos given by URL. https://curl.se/docs/copyright.html.
- **The models**: the installer downloads them unchanged from Hugging Face, each under the license its `model.json` names.
