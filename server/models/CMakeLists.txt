# The models: kernel files, and the table that loads and unloads what is made with them.
add_library(nib_models STATIC kernel_file.cpp kernel_file.h table.cpp table.h turns.cpp turns.h)
target_link_libraries(nib_models PUBLIC nib_api nib_base ${CMAKE_DL_LIBS})
