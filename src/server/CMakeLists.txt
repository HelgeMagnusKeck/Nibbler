# The server component: the HTTP API of S14 on fp4_net and fp4_chat, the engine interface (engine_api.h), the
# FakeEngine that stands in for src/engine, the dashboard page and nibbler.exe.

# The dashboard page (GET /, /dashboard) is compiled in: embed.cmake writes its bytes into a generated header.
set(FP4_DASHBOARD_H "${CMAKE_CURRENT_BINARY_DIR}/generated/dashboard_html.h")
add_custom_command(
    OUTPUT "${FP4_DASHBOARD_H}"
    COMMAND "${CMAKE_COMMAND}" "-DIN=${CMAKE_CURRENT_SOURCE_DIR}/dashboard.html" "-DOUT=${FP4_DASHBOARD_H}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/embed.cmake"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/dashboard.html" "${CMAKE_CURRENT_SOURCE_DIR}/embed.cmake"
    COMMENT "Embedding the dashboard page"
    VERBATIM)

add_library(fp4_server STATIC
    server.cpp
    generate.cpp
    monitor.cpp
    agents.cpp
    fake_engine.cpp
    util.cpp
    dialects.cpp
    tool_order.cpp
    writers.cpp
    dialects.h
    tool_order.h
    writers.h
    server.h
    api.h
    job.h
    monitor.h
    agents.h
    util.h
    engine_api.h
    fake_engine.h
    dashboard.html
    "${FP4_DASHBOARD_H}"
)
target_include_directories(fp4_server PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(fp4_server PUBLIC fp4_net fp4_chat fp4_json fp4_text bcrypt synchronization)

add_executable(nibbler main.cpp)
# The real engine when src/engine is part of the build (generator expressions: it is added after this folder).
target_link_libraries(nibbler PRIVATE fp4_server $<TARGET_NAME_IF_EXISTS:fp4_engine>)
target_compile_definitions(nibbler PRIVATE $<$<TARGET_EXISTS:fp4_engine>:FP4_WITH_ENGINE>)
