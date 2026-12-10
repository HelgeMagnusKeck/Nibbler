# server_tests: the HTTP server with the FakeEngine, driven over real sockets (own client and curl.exe) with Basalt's
# captured requests (tests/golden/basalt/agent, chat, raw) and hand-made ones.
add_executable(server_tests
    server_tests.cpp
    golden.cpp
    sections.cpp
    dialect_tests.cpp
    agents_tests.cpp
    dashboard_tests.cpp
    client.cpp
    client.h
    check.h
)
target_link_libraries(server_tests PRIVATE fp4_server ws2_32)
target_compile_definitions(server_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
