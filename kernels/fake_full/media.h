// media.h - what the full fake model sees of pictures and videos: the mean colour of each frame it looks at.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "sdk/api/kernel.h"

namespace fake_full {

// A picture or video in a prompt. chat() fills in where it stands, prepare() what it shows.
struct Seen {
    const nibbler::Media* media = nullptr;
    size_t at = 0, tokens = 0;            // its place among the prompt's tokens
    std::vector<uint32_t> colours;        // 0xRRGGBB, one per frame looked at; empty until prepare() has run
};

// The frames the model looks at: a picture's only one, of a video one a second, at most 8.
std::vector<int64_t> frames_of(const nibbler::Media& media);
// Its tokens in the prompt, from the size alone: one per frame and per 32 x 32 pixels, at most 64 a frame.
size_t tokens_of(const nibbler::Media& media);
// Decodes the frames and computes their mean colours. Takes as long as decoding takes.
nibbler::Result<std::vector<uint32_t>> look_at(const nibbler::Media& media);
// "1: picture 64x48 #ff0000", one line for each.
std::string describe(const std::vector<Seen>& seen);

}  // namespace fake_full
