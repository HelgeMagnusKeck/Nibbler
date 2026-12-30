# The APIs clients speak: requests turned into chat requests, and the answers in each API's own form.
add_library(nib_dialects STATIC translate.cpp writer.cpp chat_writer.cpp messages_writer.cpp responses_writer.cpp values.cpp
    translate.h writer.h writers.h values.h)
target_link_libraries(nib_dialects PUBLIC nib_base nib_json nib_text)
