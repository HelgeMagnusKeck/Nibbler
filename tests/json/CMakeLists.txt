# json_tests: conformance, the comparison with Python's json module, robustness and speed.
add_executable(json_tests json_tests.cpp conformance.cpp differential.cpp robustness.cpp speed.cpp attack.cpp check.h)
target_link_libraries(json_tests PRIVATE nib_json)
# cases.bin, written by gen_cases.py, is read from the source folder.
target_compile_definitions(json_tests PRIVATE JSON_TEST_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
