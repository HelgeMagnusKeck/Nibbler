# translate_tests: requests of the other APIs as chat requests. writer_tests: the answers of all APIs, event by event.
add_executable(translate_tests translate_tests.cpp check.h)
target_link_libraries(translate_tests PRIVATE nib_dialects)
add_executable(writer_tests writer_tests.cpp check.h)
target_link_libraries(writer_tests PRIVATE nib_dialects)
