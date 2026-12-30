# install_tests.py: kernels that have the names and the options of those with earlier installations (kernel.cpp), and
# one of them in a second version.
foreach(each qwen4=1.2.3 nano5=1.2.3 nano5=1.10.0 cascade3=1.2.3)
    string(REPLACE "=" ";" each ${each})
    list(POP_FRONT each name version)
    set(target install_test_${name}_${version})
    nibbler_kernel(${target} SOURCES kernel.cpp)
    string(TOUPPER ${name} upper)
    target_compile_definitions(kernel_${target} PRIVATE KERNEL_${upper} KERNEL_VERSION="${version}")
    set(dir ${CMAKE_BINARY_DIR}/bin/install_test/${name}-${version})
    set_target_properties(kernel_${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${dir} LIBRARY_OUTPUT_DIRECTORY ${dir})
endforeach()
