// gbnf.cpp - compile_gbnf (gbnf.h): parse (gbnf_parse), build the byte-level pushdown automaton (gbnf_fsm) and walk the
// vocabulary's trie from every node to precompute its mask (gbnf_mask, in parallel). README.md "The engine" has the
// design.
#include "server/grammar/gbnf.h"

#include <chrono>

#include "server/grammar/gbnf_fsm.h"
#include "server/grammar/gbnf_mask.h"
#include "server/grammar/gbnf_parse.h"
#include "server/grammar/gbnf_state.h"

namespace nibbler::grammar {

Result<std::shared_ptr<const Grammar>> compile_gbnf(std::string_view text, std::shared_ptr<const Vocabulary> vocabulary,
                                                    CompileStats* stats) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto ms = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
    if (stats) *stats = {};
    Result<gbnf::Ast> ast = gbnf::parse(text, *vocabulary);
    if (!ast) return std::unexpected(std::move(ast.error()));
    auto compiled = std::make_shared<gbnf::Compiled>();
    const gbnf::BuildOptions options;
    // one deadline for the whole compile (a request waits on it): whatever the text, it ends within about max_ms
    const auto deadline = gbnf::deadline_in(options.max_ms);
    gbnf::Budget machine_budget(options.max_machine_work, deadline), walk_budget(options.max_walk_cost, deadline);
    Result<> built = gbnf::build_machine(*ast, text, options, compiled->m, &machine_budget);
    if (built)
        built = gbnf::build_masks(compiled->m, *vocabulary, 0, options.max_walk_cost, compiled->masks, gbnf::kGroupFrom,
                                  &walk_budget);
    if (stats) stats->ms = ms();
    if (!built) {
        if (stats) stats->timed_out = machine_budget.out_of_time() || walk_budget.out_of_time();
        return std::unexpected(std::move(built.error()));
    }
    compiled->vocabulary = std::move(vocabulary);
    if (stats) {
        stats->bytes = compiled->bytes();
        stats->rules = static_cast<int>(ast->rules.size());
        stats->states = compiled->m.nodes;
    }
    return compiled;
}

}  // namespace nibbler::grammar
