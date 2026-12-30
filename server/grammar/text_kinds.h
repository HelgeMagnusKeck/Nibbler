// text_kinds.h - whether an argument of a tool call is a string: in a call format that writes each argument in a block
// of its own (CallFormat::Arguments::blocks) a string stands there as it is, any other value as JSON.
#pragma once

#include "sdk/json/json.h"

namespace nibbler::grammar {

struct TextKinds {
    bool text = false;   // the value may be a string: its text is taken as it is
    bool null = false;   // null is one of its types: the text "null" is JSON null
};

// Of a parameter's schema: an all-string enum, type "string", a type list naming "string", or a single anyOf / oneOf /
// one-branch allOf of plain string and null types is text.
TextKinds text_kinds(const json::Value& schema) noexcept;

}  // namespace nibbler::grammar
