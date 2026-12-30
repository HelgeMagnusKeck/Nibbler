// gbnf_state.h - the compiled grammar: the Machine, its precomputed masks and the vocabulary. compile_gbnf (gbnf.cpp)
// fills one; start() hands out states that keep it alive.
#pragma once

#include <memory>

#include "sdk/api/kernel.h"
#include "server/grammar/gbnf_fsm.h"
#include "server/grammar/gbnf_mask.h"
#include "server/grammar/vocabulary.h"

namespace nibbler::grammar::gbnf {

class Compiled final : public Grammar, public std::enable_shared_from_this<Compiled> {
public:
    Machine m;
    Masks masks;
    std::shared_ptr<const Vocabulary> vocabulary;

    std::unique_ptr<GrammarState> start() const override;
    size_t bytes() const { return sizeof(*this) + m.bytes() + masks.bytes(); }
};

}  // namespace nibbler::grammar::gbnf
