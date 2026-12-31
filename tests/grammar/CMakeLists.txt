# grammar_test_model: vocabularies and call formats made for the tests; no model file is read. gbnf_oracle, schema_check:
# a reference recognizer for grammar texts and a JSON schema validator, both without code of server/grammar.
add_library(grammar_test_model STATIC test_model.cpp test_model.h gbnf_oracle.cpp gbnf_oracle.h schema_check.cpp schema_check.h)
target_link_libraries(grammar_test_model PUBLIC nib_grammar)
# The schemas and golden texts are read from the source folder.
target_compile_definitions(grammar_test_model PUBLIC GRAMMAR_TEST_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

# gbnf_tests: the engine; every mask against the reference matcher gbnf_ref.h.
add_executable(gbnf_tests gbnf_tests.cpp gbnf_ref.h)
# schema_tests: the JSON schema compiler over the corpus in schemas/.
add_executable(schema_tests schema_tests.cpp)
# call_grammar_tests: tool calls in three formats, read back.
add_executable(call_grammar_tests call_grammar_tests.cpp tool_set.h)
# grammar_cross_tests: the engine against gbnf_oracle on every grammar the server writes.
add_executable(grammar_cross_tests grammar_cross_tests.cpp tool_set.h)
# structured_tests: formats, plans, texts and the cache, as the routes use them.
add_executable(structured_tests structured_tests.cpp)
foreach(test gbnf_tests schema_tests call_grammar_tests grammar_cross_tests structured_tests)
    target_link_libraries(${test} PRIVATE grammar_test_model)
endforeach()
