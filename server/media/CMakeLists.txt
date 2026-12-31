# Pictures and videos of a chat request: where their bytes come from, what they are, their frames.
if(WIN32)
    set(system windows)
else()
    set(system linux)
endif()
add_library(nib_media STATIC
    media.h library.cpp limits.h content_hash.h text.h tree.h
    inline.cpp inline.h parts.cpp parts.h tool_pictures.cpp tool_pictures.h
    picture.cpp picture.h stb_image.cpp stb.h video.cpp video.h
    ffmpeg.cpp ffmpeg.h program_${system}.cpp program.h
    fetch/address.cpp fetch/address.h fetch/url.cpp fetch/url.h fetch/network_${system}.cpp fetch/network.h
    fetch/guard.cpp fetch/guard.h fetch/fetcher.cpp fetch/fetcher.h fetch/download_${system}.cpp fetch/download.cpp
    fetch/download.h)
target_link_libraries(nib_media PUBLIC nib_api nib_base nib_json)
if(WIN32)
    target_link_libraries(nib_media PUBLIC winhttp ws2_32 iphlpapi normaliz)
else()
    set_source_files_properties(stb_image.cpp PROPERTIES COMPILE_OPTIONS -w)
    find_package(CURL REQUIRED)
    target_link_libraries(nib_media PUBLIC CURL::libcurl)
endif()
