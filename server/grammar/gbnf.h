// gbnf.h - grammar text (the GBNF dialect in README.md) compiled into a nibbler::Grammar over a model's vocabulary: the
// fast matcher an engine walks while it writes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>

#include "sdk/api/kernel.h"
#include "server/grammar/vocabulary.h"

namespace nibbler::grammar {

// GrammarState::rollback() can take back this many of the last accepted tokens; asked for more, it takes back these.
inline constexpr int32_t kMaxRollback = 160;

struct CompileStats {
    double ms = 0;            // compile time, also of a refusal
    size_t bytes = 0;         // memory the compiled grammar holds, without the vocabulary
    int rules = 0, states = 0;
    bool timed_out = false;   // refused by the time limit alone (a busy machine): the same text may compile later
};

// An error, with the line and column, when the text is not valid GBNF, names an undefined rule, has no rule "root", or
// lets a rule recurse on the left; also ("grammar too large", "grammar too expensive") when the automaton or the masks
// would go past the limits, which a compile reaches within about 1.5 s. Uses every core for some milliseconds. Any
// thread, several at once.
Result<std::shared_ptr<const Grammar>> compile_gbnf(std::string_view text, std::shared_ptr<const Vocabulary> vocabulary,
                                                    CompileStats* stats = nullptr);

}  // namespace nibbler::grammar
