// fetch_tests.cpp - pictures and videos by URL (server/media/fetch): the rules for addresses (rule_tests.cpp), the fetcher
// held to them (guard_tests.cpp), and here the downloads themselves: what is kept and for how long, redirects, limits on
// size and time. Every server is the test's own on a loopback address; nothing else is reached.
// fetch_tests [python]: the python that runs tls_server.py.
#include <algorithm>
#include <atomic>

#include "tests/media/fetch_tests.h"

namespace nibbler::media::test {

namespace {

constexpr size_t kMiB = size_t{1} << 20;

// Files, redirects, bodies that are too large, and one that takes 15 s.
class DownloadServer final : public LoopbackServer {
public:
    DownloadServer() : LoopbackServer("127.0.0.1") {}
    ~DownloadServer() override { stop(); }
    std::string photo, png;

protected:
    void serve(const std::string& path, http::Response& res) override {
        const auto moved = [&](int status, const std::string& where) {
            if (!where.empty()) res.header("Location", where);
            res.send(status, "text/plain", "moved");
        };
        if (path == "/photo.jpg") {
            res.send(200, "image/jpeg", photo);
        } else if (path == "/pic.png") {
            res.send(200, "image/png", png);
        } else if (path == "/redirect") {
            moved(302, "/photo.jpg");
        } else if (path.starts_with("/hop/")) {   // /hop/N: N more redirects after this one, then the photo
            const int n = std::atoi(path.c_str() + 5);
            static constexpr int kStatus[] = {301, 302, 303, 307, 308};   // each kind of redirect once in five hops
            moved(kStatus[n % 5], n > 0 ? "/hop/" + std::to_string(n - 1) : std::string("/photo.jpg"));
        } else if (path == "/moved-nowhere") {   // a redirect that names no place
            moved(302, "");
        } else if (path == "/moved-to-ftp") {
            moved(302, "ftp://127.0.0.1/a.png");
        } else if (path == "/gzip") {   // "hello, gzip: " and 40 times "abc", compressed
            static constexpr char kGz[] =
                "\x1f\x8b\x08\x00\x00\x00\x00\x00\x02\xff\xcb\x48\xcd\xc9\xc9\xd7\x51\x48\xaf\xca\x2c\xb0\x52\x48\x4c\x4a\x1e\x10"
                "\x04\x00\x3b\x32\x88\x54\x85\x00\x00\x00";
            res.header("Content-Encoding", "gzip");
            res.send(200, "image/png", std::string_view(kGz, sizeof kGz - 1));
        } else if (path == "/big") {   // 21 MiB with a Content-Length
            res.send(200, "image/png", big_);
        } else if (path == "/big-chunked") {   // 21 MiB in chunks, no length known before
            if (!res.begin(200, "image/png")) return;
            for (size_t at = 0; at < big_.size(); at += kMiB)
                if (!res.write(std::string_view(big_).substr(at, kMiB))) return;
        } else if (path == "/drip") {   // a byte every 300 ms for 15 s
            if (!res.begin(200, "image/png")) return;
            for (int i = 0; i < 50 && res.write("x"); ++i) sleep_ms(300);
        } else {
            res.send(404, "text/plain", "not here");
        }
    }

private:
    std::string big_ = std::string(21 * kMiB, 'x');
};

// Takes every connection and the request on it, and never answers.
class SilentPort {
public:
    SilentPort() : listener_(socket(AF_INET, SOCK_STREAM, IPPROTO_TCP)) {
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        socklen_t len = sizeof a;
        if (bind(listener_, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0 && listen(listener_, 8) == 0 &&
            getsockname(listener_, reinterpret_cast<sockaddr*>(&a), &len) == 0)
            port = ntohs(a.sin_port);
        thread_ = std::thread([this] {
            for (Socket c; (c = accept(listener_, nullptr, nullptr)) != kNoSocket;) {
                ++accepted;
                held_.push_back(c);
            }
        });
    }
    ~SilentPort() {
#ifndef _WIN32
        shutdown(listener_, SHUT_RDWR);   // close() alone leaves the thread asleep in accept()
#endif
        close_socket(listener_);
        thread_.join();
        for (const Socket c : held_) close_socket(c);
    }
    uint16_t port = 0;
    std::atomic<int> accepted{0};

private:
    Socket listener_;
    std::vector<Socket> held_;   // the thread's until it has ended
    std::thread thread_;
};

void kept(DownloadServer& server, const FetchConfig& base) {
    FetchConfig one = base;
    one.limits.cache_bytes = server.photo.size() + server.png.size() / 2;   // room for the photo, not for both
    UrlFetcher f(one);
    const auto r1 = f.get(server.url("/photo.jpg")), r2 = f.get(server.url("/photo.jpg"));
    expect(r1 && got_text(r1) == server.photo && r2 && *r1 == *r2 && server.count("/photo.jpg") == 1,
           "the photo's bytes, the second time from the cache (%d downloads)", server.count("/photo.jpg"));
    const auto r3 = f.get(server.url("/pic.png")), r4 = f.get(server.url("/photo.jpg"));   // each takes the other's place
    const FetchStats s = f.stats();
    expect(r3 && r4 && server.count("/photo.jpg") == 2 && s.evictions == 2 && s.entries == 1 && s.hits == 1 && s.downloads == 3 &&
               s.failures == 0 && s.bytes_cached == server.photo.size() &&
               s.bytes_downloaded == 2 * server.photo.size() + server.png.size() && s.download_ms > 0,
           "a cache with room for one lets the older go (%llu evictions, %llu entries)", static_cast<unsigned long long>(s.evictions),
           static_cast<unsigned long long>(s.entries));

    // a failure is given again without a download, until its time is over
    FetchConfig brief = base;
    brief.limits.failure_ms = 400;
    UrlFetcher g(brief);
    const auto e1 = g.get(server.url("/missing.png")), e2 = g.get(server.url("/missing.png"));
    const FetchStats t = g.stats();
    expect(!e1 && !e2 && got_text(e1) == "the server answered HTTP 404" && got_text(e2) == got_text(e1) &&
               server.count("/missing.png") == 1 && t.failure_hits == 1 && t.failures_kept == 1 && t.downloads == 1 && t.failures == 1,
           "a 404 is given again without a download (%d): %s", server.count("/missing.png"), got_text(e2).c_str());
    sleep_ms(450);
    const auto e3 = g.get(server.url("/missing.png"));
    expect(got_text(e3) == got_text(e1) && server.count("/missing.png") == 2 && g.stats().failure_hits == 1,
           "after 400 ms the URL is tried again (%d downloads)", server.count("/missing.png"));
    FetchConfig few = base;
    few.limits.failures_kept = 2;
    UrlFetcher k(few);
    for (const char* p : {"/gone-a.png", "/gone-b.png", "/gone-c.png"}) (void)k.get(server.url(p));
    (void)k.get(server.url("/gone-c.png"));   // kept
    (void)k.get(server.url("/gone-a.png"));   // let go: downloaded again
    expect(k.stats().failures_kept == 2 && k.stats().failure_hits == 1 && server.count("/gone-a.png") == 2,
           "two failures are kept, the oldest goes (%llu kept)", static_cast<unsigned long long>(k.stats().failures_kept));

    // several threads at once on one URL
    UrlFetcher m(base);
    std::vector<FetchedBytes> got(6);
    std::vector<std::thread> threads;
    for (FetchedBytes& b : got)
        threads.emplace_back([&] {
            if (auto r = m.get(server.url("/pic.png"))) b = *r;
        });
    for (std::thread& t2 : threads) t2.join();
    expect(std::all_of(got.begin(), got.end(), [&](const FetchedBytes& b) { return b && text_of(*b) == server.png; }) &&
               m.stats().entries == 1,
           "six threads at once get the same bytes (%llu downloads)", static_cast<unsigned long long>(m.stats().downloads));
}

void redirected(DownloadServer& server, const FetchConfig& base) {
    UrlFetcher f(base);
    expect(got_text(f.get(server.url("/redirect"))) == server.photo, "a redirect is followed");
    const std::string refused = "a redirect was refused (from https to http, or more than 5)";
    const auto five = f.get(server.url("/hop/4")), six = f.get(server.url("/hop/5"));
    expect(five && got_text(five) == server.photo, "five redirects are followed: %s", five ? "yes" : got_text(five).c_str());
    expect(!six && got_text(six) == refused, "six are refused: %s", six ? "followed" : got_text(six).c_str());
    const auto nowhere = f.get(server.url("/moved-nowhere")), ftp = f.get(server.url("/moved-to-ftp"));
    expect(!nowhere && got_text(nowhere) == refused, "a redirect without a Location: %s", got_text(nowhere).c_str());
    expect(!ftp && got_text(ftp) == refused, "a redirect to ftp: %s", got_text(ftp).c_str());
    const auto direct = f.get("ftp://127.0.0.1/a.png");
    expect(!direct && got_text(direct).find("only http and https") != std::string::npos, "an ftp URL: %s", got_text(direct).c_str());
    std::string want = "hello, gzip: ";
    for (int i = 0; i < 40; ++i) want += "abc";
    const auto gzip = f.get(server.url("/gzip"));
    expect(gzip && got_text(gzip) == want, "a compressed body arrives as its content: %s", got_text(gzip).c_str());
}

void limited(DownloadServer& server, const FetchConfig& base, std::string& what) {
    // these two are about the size: on a machine with every core busy, 21 MiB may take their time
    FetchConfig patient = base;
    patient.limits.phase_ms = 30'000;
    patient.limits.total_ms = 60'000;
    UrlFetcher p(patient);
    const auto big = p.get(server.url("/big")), chunked = p.get(server.url("/big-chunked"));
    expect(!big && got_text(big).find("more than the 20 MiB") != std::string::npos, "21 MiB with a length: %s",
           big ? "taken" : got_text(big).c_str());
    expect(!chunked && got_text(chunked).find("larger than the 20 MiB") != std::string::npos, "21 MiB in chunks: %s",
           chunked ? "taken" : got_text(chunked).c_str());

    // WinHTTP's timeouts fire on a coarse timer: a wait of 1.5 s may end after 6. So the best of three tries, each with a
    // URL of its own, as failures are kept: a limit that is wrong is late every time.
    SilentPort silent;
    UrlFetcher f(base);
    std::string error;
    int tries = 0;
    for (bool ok = false; tries < 3 && !ok;) {
        const double t = now_ms();
        const auto r = f.get("http://127.0.0.1:" + std::to_string(silent.port) + "/never.png?try=" + std::to_string(tries));
        const double ms = now_ms() - t;
        error = r ? "an answer" : got_text(r);
        ++tries;
        ok = !r && error == "the server did not answer in time (2 s per wait)" && ms > 1400 && ms < 5500;
        error += " after " + std::to_string(static_cast<int>(ms)) + " ms";
        if (ok) error.clear();
        what += (tries == 1 ? "; no answer: " : ", ") + std::to_string(static_cast<int>(ms)) + " ms for a limit of 1500";
    }
    expect(error.empty() && silent.port != 0 && silent.accepted.load() == tries, "a server that never answers: %s, %d connections",
           error.c_str(), silent.accepted.load());

    // a byte every 300 ms: within every wait, so the limit of the whole ends it
    FetchConfig whole = base;
    whole.limits.total_ms = 2500;
    UrlFetcher d(whole);
    const double t = now_ms();
    const auto drip = d.get(server.url("/drip"));
    const double ms = now_ms() - t;
    expect(!drip && got_text(drip) == "the download took longer than 3 s" && ms > 2400 && ms < 4500, "a slow drip: %s after %.0f ms",
           got_text(drip).c_str(), ms);
}

}  // namespace

void test_downloads() {
    Section s{"downloads", "kept bodies and failures, redirects, a gzip body, 21 MiB, six threads"};
    DownloadServer server;
    server.photo = text_of(data_file("photo_120x80.jpg"));
    server.png = text_of(data_file("exact_64x32.png"));
    if (!expect(server.start(), "the server starts")) return;
    FetchConfig base;
    base.allow_private = true;
    base.limits.phase_ms = 1500;
    base.limits.total_ms = 8000;
    base.log = [](std::string_view) {};
    kept(server, base);
    redirected(server, base);
    limited(server, base, s.what);
}

}  // namespace nibbler::media::test

int main(int argc, char** argv) {
    using namespace nibbler::media::test;
    const double start = now_ms();
#ifdef _WIN32
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
    if (argc > 1) g_python = argv[1];
    test_rules();
    test_guarded();
    test_downloads();
    return finish(start);
}
