# http_tests: the parser, routes, streams, disconnects and attacks over real sockets on free loopback ports.
add_executable(http_tests http_tests.cpp support.h)
target_link_libraries(http_tests PRIVATE nib_http)
