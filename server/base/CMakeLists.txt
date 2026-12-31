# Clocks, random ids and other small things every part of the server needs.
add_library(nib_base STATIC base.cpp base.h)
target_link_libraries(nib_base PUBLIC nib_json)
if(WIN32)
    target_link_libraries(nib_base PUBLIC bcrypt)
endif()
