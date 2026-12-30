# tools_tests and stops_tests: what a request says about tools and stop strings, and stop strings in a growing text.
add_executable(tools_tests tools_tests.cpp ${CMAKE_SOURCE_DIR}/server/api/tools.cpp)
target_link_libraries(tools_tests PRIVATE nib_dialects)
add_executable(stops_tests stops_tests.cpp ${CMAKE_SOURCE_DIR}/server/api/stops.cpp)
target_link_libraries(stops_tests PRIVATE nib_json)
