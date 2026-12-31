# The dashboard page, compiled in: the build turns dashboard.html into a header.
set(page "${CMAKE_CURRENT_BINARY_DIR}/generated/dashboard_html.h")
add_custom_command(
    OUTPUT "${page}"
    COMMAND "${CMAKE_COMMAND}" "-DIN=${CMAKE_CURRENT_SOURCE_DIR}/dashboard.html" "-DOUT=${page}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/embed.cmake"
    DEPENDS dashboard.html embed.cmake
    COMMENT "Embedding the dashboard page"
    VERBATIM)
add_library(nib_dashboard STATIC dashboard.cpp dashboard.h dashboard.html "${page}")
target_include_directories(nib_dashboard PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
