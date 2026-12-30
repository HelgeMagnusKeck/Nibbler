cmake_minimum_required(VERSION 3.28)

# The C and C++ runtime linked in too: the programs need only the system's own libraries and the GPU driver.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

project(nibbler VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
# No source is a C++ module: without this every file is scanned for them before it is compiled.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
# The SDK's libraries are linked into kernel files, which are shared libraries.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# NIBBLER_CUDA: build what is for NVIDIA GPUs, sdk/nvidia and the kernels that use it. The server needs none of it.
option(NIBBLER_CUDA "Build for NVIDIA GPUs, with the CUDA toolkit" ON)
if(NIBBLER_CUDA)
    set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|x86_64)$" AND NOT "$ENV{VSCMD_ARG_TGT_ARCH}" STREQUAL "arm64")
    set(NIBBLER_X64 ON)
endif()

if(MSVC)
    string(REPLACE "/Ob2" "/Ob3" CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
    # Host code: full optimisation, no RTTI, warnings are errors. /GL and /LTCG let the linker inline across files.
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:/O2> $<$<COMPILE_LANGUAGE:CXX>:/Oi>
        $<$<COMPILE_LANGUAGE:CXX>:/Gy> $<$<COMPILE_LANGUAGE:CXX>:/Gw> $<$<COMPILE_LANGUAGE:CXX>:/GL>
        $<$<COMPILE_LANGUAGE:CXX>:/GR-> $<$<COMPILE_LANGUAGE:CXX>:/utf-8> $<$<COMPILE_LANGUAGE:CXX>:/permissive->
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor> $<$<COMPILE_LANGUAGE:CXX>:/W4> $<$<COMPILE_LANGUAGE:CXX>:/WX>)
    if(NIBBLER_X64)   # AVX2, FMA and BMI
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2> $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/arch:AVX2>)
    endif()
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
    add_link_options(/LTCG /OPT:REF /OPT:ICF /INCREMENTAL:NO)
else()
    # GCC on Linux, with the intent of the MSVC flags: full optimisation, no RTTI, unused code dropped at link time.
    # The cores to compile for. "native" is right when the machine that builds is the one that runs.
    set(NIBBLER_MCPU "native" CACHE STRING "GCC -mcpu value for the host code on Arm")
    if(NIBBLER_X64)   # AVX2, FMA and BMI, as on Windows
        set(nibbler_cores -march=x86-64-v3)
        add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-march=x86-64-v3>)
    else()
        set(nibbler_cores -mcpu=${NIBBLER_MCPU})
    endif()
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:-O2> $<$<COMPILE_LANGUAGE:CXX>:${nibbler_cores}>
        # char is signed with MSVC and unsigned with GCC on Arm: the sources mean the signed one.
        $<$<COMPILE_LANGUAGE:CXX>:-fno-rtti> $<$<COMPILE_LANGUAGE:CXX>:-fsigned-char>
        # Host arithmetic rounds as on Windows: GCC would fuse a*b+c into one fma. The same for the host code nvcc
        # hands to GCC.
        $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off> $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>
        $<$<COMPILE_LANGUAGE:CXX>:-ffunction-sections> $<$<COMPILE_LANGUAGE:CXX>:-fdata-sections>
        $<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
        # #pragma warning(...) lines are for MSVC
        $<$<COMPILE_LANGUAGE:CXX>:-Wno-unknown-pragmas>
        # {.ensure_ascii = false} leaves the other members to their defaults on purpose
        $<$<COMPILE_LANGUAGE:CXX>:-Wno-missing-field-initializers>
        # a note about the ABI of older GCC versions: one binary, one compiler
        $<$<COMPILE_LANGUAGE:CXX>:-Wno-psabi>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fsigned-char> $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wno-unknown-pragmas>)
    add_link_options(-static-libstdc++ -static-libgcc -Wl,--gc-sections)
    find_package(Threads REQUIRED)
    link_libraries(Threads::Threads)
endif()

# NIBBLER_RELEASE: a build for other computers. Without it CUDA code carries line tables, which name the source files
# with their full paths.
option(NIBBLER_RELEASE "Build for other computers: no CUDA line info" OFF)
if(NIBBLER_RELEASE)
    add_compile_definitions(NIBBLER_RELEASE)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-O3>)
else()
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-O3> $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endif()
# Exact arithmetic in CUDA code: a*b+c is one rounding only where the source asks for fmaf.
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)

# Headers are included from the root of the repository: #include "sdk/api/kernel.h"
include_directories(${CMAKE_SOURCE_DIR})

include(cmake/kernel.cmake)
add_subdirectory(sdk)
add_subdirectory(server)
add_subdirectory(tests)

# Every folder under kernels/ with a CMakeLists.txt is a kernel (cmake/kernel.cmake).
set(NIBBLER_KERNELS "all" CACHE STRING "kernels to build, joined with +: all, none or folder names under kernels/")
if(NIBBLER_KERNELS STREQUAL "all")
    file(GLOB found RELATIVE ${CMAKE_SOURCE_DIR}/kernels CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/kernels/*/CMakeLists.txt)
    list(TRANSFORM found REPLACE "/CMakeLists.txt$" "")
    # A fresh clone has only the examples: the server's default kernel comes with the first build. It is for Arm.
    set(real ${found})
    list(REMOVE_ITEM real fake fake_full)
    if(NOT real AND NIBBLER_CUDA AND NOT NIBBLER_X64)
        find_package(Python3 COMPONENTS Interpreter)
        if(Python3_FOUND)
            execute_process(COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_SOURCE_DIR}/tools/get_kernels.py RESULT_VARIABLE failed)
        endif()
        if(NOT Python3_FOUND OR failed)
            message(FATAL_ERROR "the default kernel could not be fetched, which needs Git, Python 3 and the internet. "
                                "kernels=fake behind the build's name builds the server without it")
        endif()
        file(GLOB found RELATIVE ${CMAKE_SOURCE_DIR}/kernels ${CMAKE_SOURCE_DIR}/kernels/*/CMakeLists.txt)
        list(TRANSFORM found REPLACE "/CMakeLists.txt$" "")
    endif()
elseif(NOT NIBBLER_KERNELS STREQUAL "none")
    string(REPLACE "+" ";" found "${NIBBLER_KERNELS}")
endif()
foreach(kernel ${found})
    if(NOT EXISTS ${CMAKE_SOURCE_DIR}/kernels/${kernel}/CMakeLists.txt)
        message(FATAL_ERROR "there is no kernel in kernels/${kernel}: tools/get_kernels.py fetches those of the list")
    endif()
    add_subdirectory(kernels/${kernel})
endforeach()
