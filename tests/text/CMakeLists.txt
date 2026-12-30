# text_tests: byte-pair merging against the plain algorithm, and the UTF-8 stream.
add_executable(text_tests text_tests.cpp)
target_link_libraries(text_tests PRIVATE nib_text)
