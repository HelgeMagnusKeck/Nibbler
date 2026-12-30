# The kernel interface. nib_api: the parts both sides use; nib_kernel: the kernel's half of the border, linked into
# every kernel file (cmake/kernel.cmake does it).
add_library(nib_api STATIC options.cpp border.h kernel.h result.h convert.h)
add_library(nib_kernel STATIC border.cpp)
target_link_libraries(nib_kernel PUBLIC nib_api)
