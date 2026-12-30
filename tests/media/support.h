// support.h - what the tests of server/media share: counted checks, files, JSON texts kept with their trees, base64, small
// pictures, and a picture server on a loopback port.
#pragma once

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "sdk/json/json.h"
#include "server/http/http.h"

namespace nibbler::media::test {

inline long long g_checks = 0, g_failed = 0;

// Counts a check; a failed one prints its message.
#ifdef __GNUC__
__attribute__((format(printf, 2, 3)))
#endif
inline bool expect(bool ok, const char* fmt, ...) {
    ++g_checks;
    if (ok) return true;
    ++g_failed;
    std::va_list ap;
    va_start(ap, fmt);
    std::printf("  FAILED ");
    std::vprintf(fmt, ap);
    std::printf("\n");
    va_end(ap);
    std::fflush(stdout);
    return false;
}

inline double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline void sleep_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

// One part of a program: prints its line when it goes.
struct Section {
    const char* name;
    std::string what;   // may grow while the section runs
    long long checks = g_checks, failed = g_failed;
    double start = now_ms();
    ~Section() {
        std::printf("%s: %lld checks, %lld failed, %.1f s (%s)\n", name, g_checks - checks, g_failed - failed,
                    (now_ms() - start) / 1000, what.c_str());
        std::fflush(stdout);
    }
};

inline int finish(double start) {
    std::printf("%lld checks, %lld failed, %.1f s\n", g_checks, g_failed, (now_ms() - start) / 1000);
    return g_failed == 0 ? 0 : 1;
}

inline std::vector<uint8_t> read_file(const std::string& path) {
    std::vector<uint8_t> out;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return out;
    uint8_t buf[1 << 16];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out.insert(out.end(), buf, buf + n);
    std::fclose(f);
    return out;
}

inline const std::string kData = MEDIA_TEST_DIR "/data/";
// A file of tests/media/data; missing ones fail the test.
inline std::vector<uint8_t> data_file(const std::string& name) {
    auto bytes = read_file(kData + name);
    expect(!bytes.empty(), "%s can be read", (kData + name).c_str());
    return bytes;
}

inline std::string text_of(std::span<const uint8_t> b) { return {b.begin(), b.end()}; }
inline std::vector<uint8_t> bytes_of(std::string_view s) { return {s.begin(), s.end()}; }

inline std::string base64(std::span<const uint8_t> b) {
    static constexpr char k[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string s;
    for (size_t i = 0; i < b.size(); i += 3) {
        const size_t n = b.size() - i < 3 ? b.size() - i : 3;
        uint32_t v = 0;
        for (size_t j = 0; j < 3; ++j) v = v << 8 | (j < n ? b[i + j] : 0);
        for (size_t j = 0; j < 4; ++j) s += j <= n ? k[v >> (18 - 6 * j) & 63] : '=';
    }
    return s;
}
inline std::string data_url(std::string_view mime, std::span<const uint8_t> bytes) {
    return "data:" + std::string(mime) + ";base64," + base64(bytes);
}

// A JSON text and its tree, which keeps views into the text.
struct Json {
    std::string text;
    json::Document doc;
    bool ok = false;
    explicit Json(std::string_view t) : text(t) {
        json::ParseOptions o;
        o.max_nodes = 1u << 24;
        ok = doc.parse(text, o);
    }
    Json(const Json&) = delete;
    Json& operator=(const Json&) = delete;
    const json::Value& root() const { return doc.root(); }
    const json::Value& operator[](std::string_view key) const { return doc.root()[key]; }
};
inline std::string dump(const json::Value& v) {
    std::string s;
    json::dump(v, s, {.ensure_ascii = false, .item_separator = ",", .key_separator = ":"});
    return s;
}
inline std::string json_string(std::string_view s) { return dump(json::Value::string(s)); }

// A 24-bit BMP of a pattern that depends on `seed`.
inline std::vector<uint8_t> bmp(uint32_t w, uint32_t h, uint32_t seed) {
    const uint32_t stride = (w * 3 + 3) & ~3u, size = 54 + stride * h;
    std::vector<uint8_t> b(size);
    const auto put = [&](size_t at, uint32_t v, int bytes) {
        for (int i = 0; i < bytes; ++i) b[at + static_cast<size_t>(i)] = static_cast<uint8_t>(v >> (8 * i));
    };
    put(0, 0x4D42, 2);
    put(2, size, 4);
    put(10, 54, 4);
    put(14, 40, 4);
    put(18, w, 4);
    put(22, h, 4);
    put(26, 1, 2);
    put(28, 24, 2);
    put(34, stride * h, 4);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) put(54 + y * stride + x * 3, (x * 7 + y * 13) ^ (seed * 2654435761u), 3);
    return b;
}

#ifdef _WIN32
inline constexpr bool kWindows = true;
using Socket = SOCKET;
inline constexpr Socket kNoSocket = INVALID_SOCKET;
inline void close_socket(Socket s) { closesocket(s); }
#else
inline constexpr bool kWindows = false;
using Socket = int;
inline constexpr Socket kNoSocket = -1;
inline void close_socket(Socket s) { ::close(s); }
#endif

// A server on a free port of a loopback address that counts what it is asked, by path. GET only.
class LoopbackServer {
public:
    explicit LoopbackServer(const char* address) : address_(address) {
        http::Config c;
        c.address = address;
        c.port = 0;
        server_ = std::make_unique<http::Server>(c);
        server_->route(http::Method::kGet, "/*", [this](http::Request& req, http::Response& res) {
            const std::string path(req.path);
            {
                std::lock_guard lock(mu_);
                ++hits_[path];
                host_ = std::string(req.header("host"));
            }
            serve(path, res);
        });
    }
    virtual ~LoopbackServer() = default;
    // For the derived class: after its members are there, and before they go.
    bool start() {
        if (!server_->start()) return false;
        port = server_->port();
        return true;
    }
    void stop() { server_->stop(1000); }

    std::string url(std::string_view path) const {
        return "http://" + std::string(address_) + ":" + std::to_string(port) + std::string(path);
    }
    int count(std::string_view path) {
        std::lock_guard lock(mu_);
        const auto it = hits_.find(path);
        return it == hits_.end() ? 0 : it->second;
    }
    int total() {
        std::lock_guard lock(mu_);
        int n = 0;
        for (const auto& [path, hits] : hits_) n += hits;
        return n;
    }
    std::string host() {   // the last request's Host line
        std::lock_guard lock(mu_);
        return host_;
    }
    uint16_t port = 0;

protected:
    virtual void serve(const std::string& path, http::Response& res) = 0;

private:
    const char* address_;
    std::unique_ptr<http::Server> server_;
    std::mutex mu_;
    std::map<std::string, int, std::less<>> hits_;
    std::string host_;
};

// Files by path; 404 for the rest.
class FileServer final : public LoopbackServer {
public:
    FileServer() : LoopbackServer("127.0.0.1") {}
    ~FileServer() override { stop(); }
    void add(std::string path, std::string type, std::span<const uint8_t> body) {
        files_[std::move(path)] = {std::move(type), text_of(body)};
    }

protected:
    void serve(const std::string& path, http::Response& res) override {
        const auto it = files_.find(path);
        if (it == files_.end()) res.send(404, "text/plain", "not here");
        else res.send(200, it->second.first, it->second.second);
    }

private:
    std::map<std::string, std::pair<std::string, std::string>> files_;
};

}  // namespace nibbler::media::test
