// front.h - the fake model's text side: a small built-in vocabulary, a chat format and the reader of its replies.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "sdk/api/kernel.h"
#include "sdk/text/bpe.h"

namespace fake {

// The control tokens stand behind the byte tokens and the words.
enum class Control : int32_t { end, system, user, assistant, think, end_think, count };

// A rendered prompt. `reply` is this kernel's own knowledge about the request: the engine gets it with the prompt and
// writes it. A real kernel keeps here what its engine needs besides the tokens.
struct FakePrompt final : nibbler::Prompt {
    std::vector<int32_t> tokens;
    std::vector<int32_t> reply;
    std::string kept_text;
};

class FakeFront final : public nibbler::Front {
public:
    explicit FakeFront(int32_t max_context);

    const nibbler::Facts& facts() const override { return facts_; }
    nibbler::Result<std::unique_ptr<nibbler::Prompt>> chat(std::string_view request,
                                                           const nibbler::RenderOptions&) const override;
    nibbler::Result<std::unique_ptr<nibbler::Prompt>> prompt(std::string_view text, bool special) const override;
    nibbler::Result<std::unique_ptr<nibbler::Prompt>> prompt(std::span<const int32_t> ids) const override;
    std::unique_ptr<nibbler::Parser> parser(const nibbler::Prompt& prompt) const override;
    void encode(std::string_view text, bool special, std::vector<int32_t>& ids) const override;
    std::string_view token_bytes(int32_t id) const override;
    bool special(int32_t id) const override { return id >= first_control_ && id < facts_.vocab; }

    int32_t id(Control c) const { return first_control_ + static_cast<int32_t>(c); }

private:
    std::string bytes_;               // the bytes of all tokens, one after the other
    std::vector<uint32_t> offset_;    // token i is bytes_[offset_[i] .. offset_[i + 1])
    int32_t first_control_ = 0;
    nibbler::text::BytePairs pairs_;
    nibbler::Facts facts_;
    int32_t end_id_ = 0;
    std::vector<int32_t> wrap_up_;
};

}  // namespace fake
