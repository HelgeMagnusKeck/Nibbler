# border_tests: every field of the interface through a real kernel file, and kernel files the server must refuse.
nibbler_kernel(border_mirror SOURCES mirror.cpp values.h)
foreach(wrong version incomplete none)
    nibbler_kernel(border_${wrong} SOURCES wrong.cpp)
    string(TOUPPER ${wrong} define)
    target_compile_definitions(kernel_border_${wrong} PRIVATE WRONG_${define})
endforeach()
foreach(name mirror version incomplete none)
    # Not among the server's own kernels.
    set_target_properties(kernel_border_${name} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/border/${name}
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/border/${name})
endforeach()
add_executable(border_tests border_tests.cpp values.h)
target_link_libraries(border_tests PRIVATE nib_models)
add_dependencies(border_tests kernel_border_mirror kernel_border_version kernel_border_incomplete kernel_border_none)
target_compile_definitions(border_tests PRIVATE BORDER_KERNELS="${CMAKE_BINARY_DIR}/bin/border")
