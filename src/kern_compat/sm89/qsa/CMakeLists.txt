cmake_minimum_required(VERSION 3.28)
set(CMAKE_CUDA_ARCHITECTURES "89-real" CACHE STRING "" FORCE)
set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
project(nibbler_qsa_sm89 LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../../..)
find_package(CUDAToolkit REQUIRED)
add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:-O2> $<$<COMPILE_LANGUAGE:CXX>:-march=native> $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3> $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false> $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>
)
add_library(fp4_kern_qsa_sm89 STATIC qsa.cu)
target_link_libraries(fp4_kern_qsa_sm89 PUBLIC CUDA::cudart_static)
add_executable(kern_qsa_tests_sm89 qsa_tests_sm89.cu)
target_link_libraries(kern_qsa_tests_sm89 PRIVATE fp4_kern_qsa_sm89)
target_compile_definitions(kern_qsa_tests_sm89 PRIVATE FP4_QSA_FIXTURE=\"${CMAKE_CURRENT_SOURCE_DIR}/../../../../tests/kern/qsa/fixture.bin\")
