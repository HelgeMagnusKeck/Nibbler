# JSON: the reader (a tree in one arena), the printer (Python's json.dumps byte for byte) and the writer for streaming
# events, and the builder for everything else. Standard library only.
add_library(nib_json STATIC json.cpp parse.cpp dump.cpp writer.cpp builder.cpp utf8.cpp json.h writer.h builder.h simd.h utf8.h)
