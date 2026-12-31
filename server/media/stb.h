// stb.h - stb_image as the server uses it: memory input only, JPEG, PNG, BMP and GIF. Everything else goes to ffmpeg,
// which is stricter than stb_image in telling what a file is. Include this, never stb_image.h.
#pragma once

#define STBI_NO_STDIO
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_MAX_DIMENSIONS 65536

#pragma warning(push, 0)
#include "third_party/stb/stb_image.h"
#pragma warning(pop)
