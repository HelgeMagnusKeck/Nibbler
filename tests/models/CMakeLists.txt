# table_tests: loading, unloading and the turns between models, with a kernel that can be told to be slow or to fail.
add_executable(table_tests table_tests.cpp)
target_link_libraries(table_tests PRIVATE nib_models)
# Three for the GPUs of one maker and one for those of another.
foreach(name test test_b test_c test_other)
    nibbler_kernel(table_${name} SOURCES kernel.cpp)
    set_target_properties(kernel_table_${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/table_test/${name}
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/table_test/${name})
    target_compile_definitions(kernel_table_${name} PRIVATE TEST_NAME="${name}" TEST_GPU="${CMAKE_BINARY_DIR}/bin/table_test/gpu"
        TEST_MAKER="$<IF:$<STREQUAL:${name},test_other>,amd,nvidia>")
    add_dependencies(table_tests kernel_table_${name})
endforeach()
target_compile_definitions(table_tests PRIVATE TEST_KERNEL="${CMAKE_BINARY_DIR}/bin/table_test" TEST_GPU="${CMAKE_BINARY_DIR}/bin/table_test/gpu")

# turns_tests: whose turn it is on the GPU, among engines side by side.
add_executable(turns_tests turns_tests.cpp)
target_link_libraries(turns_tests PRIVATE nib_models)
