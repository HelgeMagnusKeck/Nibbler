# The routes: what clients ask and how they are answered.
add_library(nib_routes STATIC fields.cpp generate.cpp generation.cpp guard.cpp models.cpp problem.cpp render.cpp routes.cpp
    service.cpp status.cpp stops.cpp text.cpp tool_order.cpp tools.cpp
    fields.h generate.h generation.h guard.h models.h problem.h render.h reply.h routes.h service.h status.h stops.h
    thinking.h tool_order.h tools.h)
target_compile_definitions(nib_routes PRIVATE NIBBLER_VERSION="${PROJECT_VERSION}")
target_link_libraries(nib_routes PUBLIC nib_http nib_models nib_dialects nib_grammar nib_media nib_watch nib_base nib_json
    PRIVATE nib_dashboard nib_text)
