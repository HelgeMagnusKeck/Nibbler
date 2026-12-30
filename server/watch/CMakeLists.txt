# What the server tells about its work: the request monitor, the totals, the agents view and the experts view.
add_library(nib_watch STATIC monitor.cpp agents.cpp routes.cpp monitor.h agents.h routes.h)
target_link_libraries(nib_watch PUBLIC nib_base nib_json PRIVATE nib_text)
