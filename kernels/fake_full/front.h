// front.h - the full fake model's text side: its vocabulary and its chat format, with tools, thinking, forced calls,
// pictures and videos.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "media.h"
#include "settings.h"
#include "sdk/api/kernel.h"
#include "sdk/json/json.h"
#include "sdk/text/bpe.h"

namespace fake_full {

// The control tokens are the first ids of the vocabulary.
enum Control : int32_t {
    kEnd, kStop, kSystem, kUser, kAssistant, kTool, kThink, kEndThink, kCall, kArgs, kEndCall, kPicture, kVideo,
    kControls
};

// One thing the model does: it writes a token, or something happens to the request (script.h).
struct Step {
    enum class Kind { token, slow, fail, hang, tell_prompt, tell_pictures, tell_request };
    Kind kind = Kind::token;
    int32_t value = 0;     // token: its id; slow: milliseconds
};

// What the model does with a message, from its commands (script.h).
struct Script {
    std::vector<Step> thinking;    // empty: the message says nothing about it
    std::vector<Step> answer;
};

// A rendered prompt with what the engine and the parser want to know about the request.
struct FullPrompt final : nibbler::Prompt {
    std::vector<int32_t> tokens;
    std::vector<int32_t> opening;      // of a forced call: in the prompt, or written after the thinking
    bool opened = false;               // it is in the prompt
    std::vector<int32_t> prediction;   // the text the request expects in the reply
    std::vector<Seen> media;
    std::vector<Step> script;          // what the model will do
    std::string kept_text;
};

class FullFront final : public nibbler::Front {
public:
    FullFront(const Settings& settings, const nibbler::Model& model);

    const nibbler::Facts& facts() const override { return facts_; }
    nibbler::Result<std::unique_ptr<nibbler::Prompt>> chat(std::string_view request,
                                                           const nibbler::RenderOptions&) const override;
    nibbler::Result<std::unique_ptr<nibbler::Prompt>> prompt(std::string_view text, bool special) const override;
    nibbler::Result<std::unique_ptr<nibbler::Prompt>> prompt(std::span<const int32_t> ids) const override;
    std::unique_ptr<nibbler::Parser> parser(const nibbler::Prompt& prompt) const override;
    void encode(std::string_view text, bool special, std::vector<int32_t>& ids) const override;
    std::string_view token_bytes(int32_t id) const override;
    bool special(int32_t id) const override { return id >= 0 && id < kControls; }

    std::vector<int32_t> encoded(std::string_view text, bool special = false) const {
        std::vector<int32_t> ids;
        encode(text, special, ids);
        return ids;
    }
    // How a call begins: before the name, or with a name up to its arguments.
    std::vector<int32_t> call_opening(std::string_view name = {}) const;

private:
    nibbler::Result<> add_message(const nibbler::json::Value& message, std::span<const nibbler::Media* const> media,
                                  FullPrompt& p) const;
    nibbler::Result<> add_content(const nibbler::json::Value& content, std::span<const nibbler::Media* const> media,
                                  FullPrompt& p) const;
    void finish(FullPrompt& p, Script script, bool want_text) const;
    nibbler::Result<std::unique_ptr<nibbler::Prompt>> raw(std::vector<int32_t> ids) const;

    const Settings settings_;
    std::string bytes_;               // the bytes of all text tokens, one after the other
    std::vector<uint32_t> offset_;    // token i is bytes_[offset_[i] .. offset_[i + 1]); nothing for control tokens
    nibbler::text::BytePairs pairs_;
    std::vector<int32_t> wrap_up_, label_;   // label_: what stands between kCall and the name
    nibbler::Facts facts_;
};

}  // namespace fake_full
