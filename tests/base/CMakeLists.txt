# base_tests: the server's small helpers and the JSON builder.
add_executable(base_tests base_tests.cpp)
target_link_libraries(base_tests PRIVATE nib_base)
