# The SDK: what a kernel is written against. Each helper is a library of its own; a kernel links what it uses.
add_subdirectory(api)
add_subdirectory(json)
add_subdirectory(text)
if(NIBBLER_CUDA)
    add_subdirectory(nvidia)
endif()
