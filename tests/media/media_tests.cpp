// media_tests.cpp - pictures and videos of a request (server/media) without the internet: everything but the fetcher's
// address rules, which fetch_tests has. No GPU. What needs ffmpeg says "skipped" when it is not on PATH.
//   media_tests [inline] [pictures] [video] [programs] [tool-pictures] [attach]      (none named: all of them)
#include "tests/media/media_tests.h"

#include <cstring>
#include <filesystem>
#include <random>

#include "server/media/ffmpeg.h"
#include "tests/media/support.h"

namespace nibbler::media::test {

const std::string& temp_folder() {
    static const std::string folder = [] {
        const auto path = std::filesystem::temp_directory_path() / ("nibbler-media-tests-" + std::to_string(std::random_device{}()));
        std::filesystem::create_directories(path);
        return path.string();
    }();
    return folder;
}

size_t files_in_temp() {
    size_t n = 0;
    for ([[maybe_unused]] const auto& entry : std::filesystem::directory_iterator(temp_folder())) ++n;
    return n;
}

}  // namespace nibbler::media::test

int main(int argc, char** argv) {
    using namespace nibbler::media::test;
    if (argc > 2 && std::strcmp(argv[1], "--child") == 0) return run_child(argc, argv);
    const double start = now_ms();
#ifdef _WIN32
    SetEnvironmentVariableA("TMP", temp_folder().c_str());
#else
    setenv("TMPDIR", temp_folder().c_str(), 1);
#endif
    if (!nibbler::media::ffmpeg_available())
        std::printf("ffmpeg and ffprobe are not on PATH: videos and the formats that need them are skipped\n");
    const std::pair<const char*, void (*)()> parts[] = {
        {"inline", test_inline},     {"pictures", test_pictures},           {"video", test_video},
        {"programs", test_programs}, {"tool-pictures", test_tool_pictures}, {"attach", test_attach},
    };
    for (const auto& [name, run] : parts) {
        bool wanted = argc < 2;
        for (int i = 1; i < argc; ++i) wanted = wanted || std::strcmp(argv[i], name) == 0;
        if (!wanted) continue;
        run();
        expect(files_in_temp() == 0, "%s: no temporary file is left (%zu are)", name, files_in_temp());
    }
    std::error_code ignored;
    std::filesystem::remove_all(temp_folder(), ignored);
    return finish(start);
}
