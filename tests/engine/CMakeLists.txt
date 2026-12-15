# engine_mrope_tests: design T3 (docs/design/vision.md 7) - the three-axis positions of src/engine/mrope.cpp against
# tools/ref/mrope_ref.py's reference (mrope_cases.txt), the chunk table, the cache keys. CPU only, no model.
add_executable(engine_mrope_tests mrope_tests.cpp)
target_link_libraries(engine_mrope_tests PRIVATE fp4_engine_mrope)
target_compile_definitions(engine_mrope_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")

# engine_routes_tests: the model view's host parts (src/engine/route_rows.h, src/server/routes.h): which window row's
# experts belong to which token, and the route log's since rules, ring and seqlocks. CPU only, no model.
add_executable(engine_routes_tests routes_tests.cpp)

# engine_media_tests: a GPU smoke test of the image path of the Core (design W4): the test form's bit identity, a real
# grid read in pieces, chunks and windows to the same state, the refusals. Loads the model: run through tools\gpu.ps1
# with --model-dir and --w4-file.
find_package(CUDAToolkit REQUIRED)
add_executable(engine_media_tests media_tests.cpp)
target_link_libraries(engine_media_tests PRIVATE fp4_engine CUDA::cudart)

# engine_vision_probe: a measurement, not a test - the engine's sensitivity on a vision fixture (tests/forward/fixtures)
# to its KV cell format and to one-step moves of the image rows (KL per region and cell). Loads the model.
add_executable(engine_vision_probe vision_probe.cpp)
target_link_libraries(engine_vision_probe PRIVATE fp4_engine fp4_json CUDA::cudart)
target_compile_definitions(engine_vision_probe PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
