# server/media - the pictures and videos of a request

Library target `nib_media`. It takes a chat request as a client sent it, gets the bytes of every picture and video, and
gives the request back with `media:N` in their places and a list of `nibbler::Media` for the kernel. Sizes for the
model, frame sampling and patches are the kernel's. Tests: `tests/media` (targets `media_tests`, `fetch_tests`).

| Header | What |
|---|---|
| `media.h` | `Library::attach`: the way in, and all the server needs |
| `limits.h` | sizes and times a file may cost |
| `inline.h` | base64 and `data:` URLs, and `elide_media`, which takes them out of a request's text for a log |
| `parts.h` | which parts of a message are pictures or videos, and where their bytes are |
| `tool_pictures.h` | pictures that a client's fetch tool returned as text |
| `picture.h`, `video.h` | decoding; `ffmpeg.h` and `program.h` run ffmpeg and ffprobe |
| `fetch/fetcher.h` | downloads with a cache; `fetch/guard.h` says which addresses they may go to |

## What is accepted

| Part | Bytes from |
|---|---|
| `{"type": "image_url", "image_url": {"url": U}}`, `"image_url": U`, `{"type": "input_image", "image_url": U}`, `{"type": "image", "image": U}`; the same with `video` | `U`: a `data:` URL, an http(s) URL |
| `{"type": "image", "source": {"type": "base64", "data": B}}`, `{"type": "url", "url": U}` as source | base64, or a URL |

Files on the server's disk and file ids are refused. Everything of a part but its bytes (`detail`, for example) is
dropped. Other parts and members keep their order and their text.

- Pictures: JPEG, PNG, BMP and GIF (the first frame) in the server itself, other formats through ffmpeg. Upright by
  their EXIF orientation, transparency laid on white.
- Videos: anything ffmpeg reads. The frames are counted from the packets, not from the header, and only those the
  kernel asks for are decoded and handed over, one at a time. Frames the decoder does not deliver are given as the last
  one that came.
- ffmpeg and ffprobe are looked for on PATH once. Without them videos and the other picture formats are refused.
- A file seen before costs a hash: its size and frame count are remembered (1,024 files), and its bytes by URL are cached.

## Pictures in tool results

A fetch tool that reads a picture as text gives the model thousands of broken characters. When a tool result is such a
text (a `URL:` line, a `Content-Type: image/...` line, then `--- Content ---`), the server downloads the URL itself, puts
a note in place of the text and the picture behind the result. If it cannot, the note says why. This is on when the
model reads pictures and downloads are allowed.

## Downloads

http and https, at most 20 MiB and 20 s, at most 5 redirects, never from https to http. Only public addresses are
connected to, on every redirect too; `Config::fetch_private` (`--image-fetch-private`) lifts that, and `Config::fetch`
off (`--no-image-fetch`) ends downloads. The client is told that an address is not public; which address it was goes to
the log only. `fetch/guard.h` has the reasons and what the check cannot see.

The bodies stay in a cache of 64 MiB, so a history sent again gives the same prompt without a download. A failure is
kept for a minute.
