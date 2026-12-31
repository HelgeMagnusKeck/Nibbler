# The HTTP/1.1 server: sockets, parsing, one thread per connection, server-sent events; and a small client.
add_library(nib_http STATIC server.cpp parse.cpp client.cpp http.h parse.h client.h)
if(WIN32)
    target_link_libraries(nib_http PUBLIC ws2_32)
endif()
