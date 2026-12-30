// script.h - what the scripted model does with a message. Lines that begin with '!' and a small letter are commands
// (README.md lists them); without one the model repeats the message.
#pragma once

#include <string_view>
#include <vector>

#include "front.h"

namespace fake_full {

// An error is a sentence about the command that is wrong.
nibbler::Result<Script> read_script(const FullFront& front, std::string_view message, bool shout);

// The rest of an answer whose first call the prompt has opened: with the name `forced`, or before the name when it is
// empty. What would have come before the call is dropped. An answer without a call gets one to `otherwise`.
void continue_call(const FullFront& front, std::vector<Step>& answer, std::string_view forced, std::string_view otherwise);

void append(std::vector<Step>& steps, const std::vector<int32_t>& tokens);
// Puts a text in the place of every step of this kind.
void fill_in(const FullFront& front, std::vector<Step>& steps, Step::Kind kind, std::string_view text);

}  // namespace fake_full
