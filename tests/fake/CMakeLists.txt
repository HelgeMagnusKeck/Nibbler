# fake_tests: the example kernels through their kernel files, every ability of the full one switched on and off.
add_executable(fake_tests fake_tests.cpp support.h)
target_link_libraries(fake_tests PRIVATE nib_models nib_json)
target_compile_definitions(fake_tests PRIVATE FAKE_KERNELS="${CMAKE_BINARY_DIR}/bin/kernels"
    FAKE_MODELS="${CMAKE_SOURCE_DIR}/kernels")
# The kernels are defined after the tests, and a build may leave them out: then the test says that it misses one.
function(fake_tests_kernels)
    foreach(kernel fake fake_full)
        if(TARGET kernel_${kernel})
            add_dependencies(fake_tests kernel_${kernel})
        endif()
    endforeach()
endfunction()
cmake_language(DEFER DIRECTORY ${CMAKE_SOURCE_DIR} CALL fake_tests_kernels)
