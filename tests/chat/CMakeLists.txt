# chat_tests: the encoder against Basalt's prompts and the generated cases (cases.json, written by gen_cases.py), the
# parser against Basalt's replies, round trips, hostile output, speed, the widening of media pads (media_tests.cpp)
# and the name constraint of a forced tool call (call_names_tests.cpp).
add_executable(chat_tests
    chat_tests.cpp
    golden.cpp
    cases.cpp
    parser_tests.cpp
    speed.cpp
    media_tests.cpp
    call_names_tests.cpp
    check.h
)
target_link_libraries(chat_tests PRIVATE fp4_chat)
target_compile_definitions(chat_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
