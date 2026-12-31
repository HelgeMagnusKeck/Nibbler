// test_model.h - models for the grammar tests that need no model file: fronts with a vocabulary made from the tests' own
// texts and three ways to write a tool call, and a reader of those calls that shares no code with server/grammar.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "sdk/api/kernel.h"
#include "sdk/json/json.h"
#include "server/grammar/gbnf.h"
#include "server/grammar/language.h"

namespace nibbler::grammar::test {

// How a test model writes a tool call.
enum class Form {
    blocks,   // <tool_call> \n<function=NAME>\n <parameter=KEY>\nVALUE\n</parameter>\n ... </function>\n </tool_call>
    bare,     // [CALL] NAME [ARGS] {...}: control tokens only, and nothing after the arguments
    named,    // <call> {"name": "NAME", "arguments": {...}} </call>
};

// Tokens: every byte, pieces of the tests' texts (words, runs of punctuation, stretches across both, runs of one
// character up to 128 bytes, characters cut in the middle), some texts under two ids, one empty token, one longer than
// a grammar allows, and control tokens in the middle and at the end. `blocks` has another vocabulary than the other
// two. Text is split greedily, the longest token first.
class TestFront : public Front {
public:
    explicit TestFront(Form form);
    const Facts& facts() const override { return facts_; }
    Result<std::unique_ptr<Prompt>> chat(std::string_view, const RenderOptions&) const override { return fail("no chat"); }
    Result<std::unique_ptr<Prompt>> prompt(std::string_view, bool) const override { return fail("no prompt"); }
    Result<std::unique_ptr<Prompt>> prompt(std::span<const int32_t>) const override { return fail("no prompt"); }
    std::unique_ptr<Parser> parser(const Prompt&) const override { return nullptr; }
    void encode(std::string_view text, bool special, std::vector<int32_t>& ids) const override;
    std::string_view token_bytes(int32_t id) const override;
    bool special(int32_t id) const override { return id >= 0 && id < facts_.vocab && control_[static_cast<size_t>(id)]; }

private:
    std::vector<std::string> tokens_;
    std::vector<bool> control_;
    std::unordered_map<std::string_view, int32_t> text_, names_;   // the first id of each text; the control tokens
    size_t longest_ = 0;
    std::vector<int32_t> ends_;
    Facts facts_;
};

struct TestModel {
    explicit TestModel(Form form);
    TestFront front;
    std::shared_ptr<const Language> language;
    const Vocabulary& vocabulary;
    int32_t vocab, end, open, close;   // the ids of the tokens; close -1 for `bare`
    size_t words;                      // of a mask
    int32_t byte_id[256];              // the token of one byte
    // The tokens text can match, by their bytes.
    std::vector<int32_t> sorted;
    std::string_view bytes(int32_t id) const { return front.token_bytes(id); }
    // A grammar text with <[END]>, <[OPEN]> and <[CLOSE]> as this model's ids.
    std::string with_ids(std::string_view text) const;
    std::vector<int32_t> encode(std::string_view text) const;    // control tokens as plain text
    std::vector<int32_t> by_bytes(std::string_view text) const;  // one token per byte
};

// The grammar, or null with the compiler's sentence in `err`.
std::shared_ptr<const Grammar> compile(const std::string& text, const TestModel& model, std::string& err,
                                       CompileStats* stats = nullptr);
// Whether it went well; the sentence in `err` if not.
bool good(const Result<>& result, std::string& err);

// One call as a client would get it.
struct ReadCall {
    std::string name;
    std::string arguments;   // JSON
    bool complete = false;   // all of its texts were there
};
// Reads a call's body: the text after `open`, up to `close` or whatever follows the call, control tokens by name. In
// blocks a value ends at the first text that could end it, wherever it stands; it is a string when `is_text` says so
// for its key, or when it is no JSON.
struct TextKind {
    bool text = false, null = false;
};
using KindOf = TextKind (*)(const void* context, std::string_view tool, std::string_view key);
ReadCall read_call(const CallFormat& format, std::string_view body, KindOf kind_of, const void* context);

// Every call in a reply, and the text around them.
std::vector<ReadCall> read_reply(const TestModel& model, std::span<const int32_t> ids, KindOf kind_of, const void* context,
                                 std::string& content);

// A file as it is; empty when there is none.
std::string read_file(const std::string& path);
// The folder tests/grammar.
std::string test_folder();

}  // namespace nibbler::grammar::test
