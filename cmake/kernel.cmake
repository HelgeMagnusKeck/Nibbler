# nibbler_kernel(<name> SOURCES <file>... [LIBRARIES <target>...])
#
# Builds a kernel file: bin/kernels/<name>/kernel.dll on Windows, kernel.so on Linux. One of the sources names the
# kernel with NIBBLER_KERNEL(...) (sdk/api/kernel.h), which defines the one function the file exports. LIBRARIES are the
# kernel's own libraries and the SDK's helpers it uses (nib_json, nib_text).
#
# Beside the kernel file go the two files of the kernel's folder that installers and users read, where it has them:
# model.json (where the model comes from) and NOTICES.md (code by others in the kernel). docs/write-a-kernel.md says
# what is in them.
#
# A kernel's CMakeLists.txt gives every target a name that starts with the kernel's name. One for NVIDIA GPUs begins with
# nibbler_needs_cuda() and sets CMAKE_CUDA_ARCHITECTURES before its first target.
function(nibbler_kernel name)
    cmake_parse_arguments(PARSE_ARGV 1 K "" "" "SOURCES;LIBRARIES")
    set(target kernel_${name})
    set(dir ${CMAKE_BINARY_DIR}/bin/kernels/${name})
    add_library(${target} SHARED ${K_SOURCES})
    set_target_properties(${target} PROPERTIES OUTPUT_NAME kernel PREFIX ""
        RUNTIME_OUTPUT_DIRECTORY ${dir} LIBRARY_OUTPUT_DIRECTORY ${dir}
        ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/${target})
    target_link_libraries(${target} PRIVATE ${K_LIBRARIES} nib_kernel)
    foreach(file model.json NOTICES.md)
        if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${file})
            configure_file(${file} ${dir}/${file} COPYONLY)   # copied again when it changes
        else()
            file(REMOVE ${dir}/${file})
        endif()
    endforeach()
    if(NOT WIN32)
        # Without the list every symbol of the file would be visible to the other kernels in the process.
        target_link_options(${target} PRIVATE
            -Wl,--version-script=${CMAKE_SOURCE_DIR}/cmake/kernel.map -Wl,--no-undefined)
        set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS ${CMAKE_SOURCE_DIR}/cmake/kernel.map)
    endif()
endfunction()

# Leaves the file that calls it where the build has no CUDA; an error for a kernel that was asked for by name.
macro(nibbler_needs_cuda)
    if(NOT NIBBLER_CUDA)
        cmake_path(GET CMAKE_CURRENT_SOURCE_DIR FILENAME needs_cuda_kernel)
        if(NOT NIBBLER_KERNELS STREQUAL "all")
            message(FATAL_ERROR "the kernel ${needs_cuda_kernel} needs the CUDA toolkit")
        endif()
        message(STATUS "without CUDA the kernel ${needs_cuda_kernel} is left out")
        return()
    endif()
endmacro()
