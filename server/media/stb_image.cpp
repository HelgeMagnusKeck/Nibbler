// stb_image.cpp - the one place stb_image's code is compiled. Its warnings are silenced, here for MSVC and in
// CMakeLists.txt for GCC, because the project treats warnings as errors.
#pragma warning(push, 0)
#define STB_IMAGE_IMPLEMENTATION
#include "server/media/stb.h"
#pragma warning(pop)
