// language.h - what the grammars know of a model: its vocabulary, how it writes a tool call, and the token that ends a
// reply. Read from the front once; everything else in this folder works with it and never asks for the front again.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "sdk/api/kernel.h"
#include "server/grammar/vocabulary.h"

namespace nibbler::grammar {

// A text of the call format as a reply spells it: runs of bytes and control tokens in turn.
struct Piece {
    std::string text;
    int32_t token = -1;   // >= 0: this control token, and `text` is empty
};
using Pieces = std::vector<Piece>;

// CallFormat with its texts taken apart. A call is
//     open  before_name NAME after_name  ARGUMENTS  end  close
// and in the form `blocks` an argument is  before_key KEY after_key VALUE after_value.
struct CallSyntax {
    int32_t open = -1, close = -1;   // close -1: nothing follows `end`
    CallFormat::Arguments arguments = CallFormat::Arguments::json;
    Pieces before_name, after_name, before_key, after_key, after_value, end;
    // Texts no value may contain, or the call would be read as over too early: after_value and end, each without the
    // white space around it. One with a control token in it is not among them, since text never spells that token. All
    // begin with the same character, which stands nowhere else in them and which JSON writes only inside strings.
    // Always empty for the form `json`: a reader follows the JSON to its end.
    std::vector<std::string> tags;
    // Why no grammar can hold this model's calls, a sentence; empty: one can.
    std::string problem;

    // A name (key) must not contain this character, which begins what follows it; 0: nothing to keep out.
    char name_stop() const;
    char key_stop() const;
};

// Immutable; any thread. Holds no pointer into the front.
struct Language {
    std::shared_ptr<const Vocabulary> vocabulary;
    CallSyntax calls;
    int32_t end = -1;   // the token a grammar for a whole reply ends with: the first of Facts::end_ids
    std::string key;    // equal for equal languages: names this one in cache keys

    // Once per loaded front, about 50 ms. A call format no grammar can hold is no error (CallSyntax::problem).
    static Result<std::shared_ptr<const Language>> make(const Front& front);
};

}  // namespace nibbler::grammar
