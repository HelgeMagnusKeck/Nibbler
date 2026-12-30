// schema_compiler.h - internal to server/grammar: the JSON schema compiler behind json_schema.h, with the two forms
// the tool grammar needs beyond it: values whose strings cannot end a tool call's argument early, and the raw text of a
// string argument (text_kinds.h).
#pragma once

#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "sdk/api/result.h"
#include "sdk/json/json.h"
#include "server/grammar/gbnf_writer.h"
#include "server/grammar/json_schema.h"

namespace nibbler::grammar::detail {

// White space between JSON tokens: nothing, one space, or one line break and up to this many spaces or tabs
// (README.md "White space").
inline constexpr int kIndentMax = 40;

class SchemaCompiler {
public:
    // Rules go to `rules`. `tags`: texts no string may contain, because the values stand inside a tool call (language.h
    // CallSyntax::tags); they and `rules` must outlive the compiler.
    SchemaCompiler(gw::Rules& rules, const SchemaOptions& options, std::span<const std::string> tags = {});
    ~SchemaCompiler();
    SchemaCompiler(const SchemaCompiler&) = delete;
    SchemaCompiler& operator=(const SchemaCompiler&) = delete;

    // Error messages begin with this (e.g. "tool get_weather: ").
    void set_context(std::string_view where);

    // One JSON value that `schema` allows, without white space around it. "$ref" resolves against `root`; `path` is
    // where `schema` sits in it, for error messages ("#" for the root). When `self` is not empty, `schema` is `root`
    // and `self` is the rule the caller defines with the result (so "#" refers to it). An error when the schema is
    // invalid or (strict) unsupported.
    Result<gw::Ex> value(const json::Value& schema, const json::Value& root, std::string_view path,
                         std::string_view self);

    // A string argument written as raw text: the strings `schema` allows, with no quotes and no escapes, plus the
    // text null when `null_ok`.
    Result<gw::Ex> raw_text(const json::Value& schema, const json::Value& root, std::string_view path, bool null_ok);

    // Whether the last value() / raw_text() failed only because the schema allows nothing (an optional tool
    // parameter can then be left out).
    bool allows_nothing() const;

    // The tag cut of the last constrained string written with tags (schema_guard.h; the longest tag's length keeps out
    // exactly the tags, 1 every text with their first character), 0 before any.
    int guard_cut() const;

    gw::Ex any_value();
    gw::Ex any_object();
    gw::Ex raw_any();   // any raw text without a tag
    gw::Ex ws();

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

// The JSON text of a string with the escapes json.dumps writes (non-ASCII as it is). When it holds one of `tags`,
// their first character is written as a \u00XX escape.
std::string json_string_text(std::string_view s, std::span<const std::string> tags);

bool holds_tag(std::string_view s, std::span<const std::string> tags);

}  // namespace nibbler::grammar::detail
