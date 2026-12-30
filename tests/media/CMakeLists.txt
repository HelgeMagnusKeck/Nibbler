# media_tests: pictures and videos of a request. fetch_tests: the downloads and the rules for their addresses.
# Both read tests/media/data from the source folder.
add_executable(media_tests media_tests.cpp media_tests.h support.h inline_tests.cpp decode_tests.cpp program_tests.cpp attach_tests.cpp)
target_link_libraries(media_tests PRIVATE nib_media nib_http)
target_compile_definitions(media_tests PRIVATE MEDIA_TEST_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
if(WIN32)
    target_link_libraries(media_tests PRIVATE shell32)
endif()

add_executable(fetch_tests fetch_tests.cpp fetch_tests.h support.h rule_tests.cpp guard_tests.cpp)
target_link_libraries(fetch_tests PRIVATE nib_media nib_http)
target_compile_definitions(fetch_tests PRIVATE MEDIA_TEST_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
if(WIN32)
    target_link_libraries(fetch_tests PRIVATE ws2_32)
endif()
