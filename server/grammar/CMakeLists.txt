# Structured output: JSON schemas and tool calls as grammars, and the matcher an engine asks which tokens may come next.
add_library(nib_grammar STATIC
    structured.cpp language.cpp vocabulary.cpp
    json_schema.cpp schema_guard.cpp schema_numbers.cpp schema_regex.cpp text_kinds.cpp tool_calls.cpp gbnf_writer.cpp
    gbnf.cpp gbnf_fsm.cpp gbnf_mask.cpp gbnf_parse.cpp gbnf_state.cpp
    structured.h language.h vocabulary.h lru.h gbnf.h json_schema.h text_kinds.h tool_calls.h
    gbnf_expand.h gbnf_fsm.h gbnf_mask.h gbnf_parse.h gbnf_state.h gbnf_writer.h schema_compiler.h schema_guard.h
    schema_numbers.h schema_regex.h)
target_link_libraries(nib_grammar PUBLIC nib_api nib_json PRIVATE nib_base)
