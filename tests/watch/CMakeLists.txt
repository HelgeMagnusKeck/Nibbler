# watch_tests: the request monitor, the totals, the agents view, the experts view, the order of tools and the page.
add_executable(watch_tests watch_tests.cpp agents_tests.cpp monitor_tests.cpp page_tests.cpp check.h)
target_link_libraries(watch_tests PRIVATE nib_watch nib_dashboard nib_routes nib_text)
