// guard_tests.cpp - the fetcher and the addresses it may connect to, with servers of the test's own: one on 127.0.0.1
// (private), one on 127.0.0.2 (taken as public through FetchConfig::tests), and a recorder that plays proxy or TLS server
// and writes down what it is asked for. Private places are refused before a request, on every redirect hop and through a
// proxy; every request is held to the address that was checked, with the URL's name in the Host line and as SNI; a
// certificate's URLs are not fetched (tls_server.py); a name lookup has a time limit of its own. Every name is the test's
// and every connection a loopback one.
#include "tests/media/support.h"   // first: winsock2.h goes before windows.h

#ifndef _WIN32
#include <arpa/inet.h>
#include <sys/select.h>
#endif

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <optional>

#include "tests/media/fetch_tests.h"

namespace nibbler::media::test {

namespace {

// A picture server that is a forward proxy too: a request in absolute form arrives with the same path. Its redirects lead
// to port `to`.
class PictureServer final : public LoopbackServer {
public:
    explicit PictureServer(const char* address) : LoopbackServer(address) { start(); }
    ~PictureServer() override { stop(); }
    uint16_t to = 0;

protected:
    void serve(const std::string& path, http::Response& res) override {
        const std::string t = std::to_string(to);
        const auto moved = [&](const std::string& where) {
            res.header("Location", where);
            res.send(302, "text/plain", "moved");
        };
        if (path == "/pic.png") res.send(200, "image/png", "a picture");
        else if (path == "/to-private") moved("http://127.0.0.1:" + t + "/pic.png");
        else if (path == "/to-localhost") moved("http://localhost:" + t + "/pic.png");
        else if (path == "/to-evil") moved("http://evil.test:" + t + "/pic.png");
        else if (path == "/to-mapped") moved("http://[::ffff:127.0.0.1]:" + t + "/pic.png");
        else if (path == "/to-metadata") moved("http://169.254.169.254/latest/meta-data/pic.png");
        else if (path == "/to-public") moved("pic.png");
        else if (path == "/to-pictures") moved("http://pictures.test:" + std::to_string(port) + "/pic.png");
        else res.send(404, "text/plain", "not here");
    }
};

// A proxy that only writes down what it is asked for: an HTTP request line and its Host line (and for a CONNECT, the
// TLS ClientHello's server name after "200"), a SOCKS 4 or 5 target, or (as a server) a ClientHello's server name;
// then it refuses or hangs up. One connection at a time, which is all a fetch makes.
struct Recorder {
    Socket listener = kNoSocket;
    uint16_t port = 0;
    std::atomic<bool> stop{false};
    std::mutex mu;
    std::vector<std::string> seen;
    std::thread thread;

    explicit Recorder(uint32_t address = 0x7F000001) {
        listener = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(address);
        socklen_t len = sizeof a;
        if (listener == kNoSocket || bind(listener, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0 || listen(listener, 8) != 0 ||
            getsockname(listener, reinterpret_cast<sockaddr*>(&a), &len) != 0)
            return;
        port = ntohs(a.sin_port);
        thread = std::thread([this] { run(); });
    }
    ~Recorder() {
        stop = true;
        if (thread.joinable()) thread.join();
        if (listener != kNoSocket) close_socket(listener);
    }
    std::vector<std::string> take() {
        std::lock_guard lock(mu);
        return std::exchange(seen, {});
    }
    void note(std::string s) {
        std::lock_guard lock(mu);
        seen.push_back(std::move(s));
    }
    void run() {
        while (!stop) {
            fd_set r;
            FD_ZERO(&r);
            FD_SET(listener, &r);
            timeval tv{0, 50'000};
            if (select(static_cast<int>(listener + 1), &r, nullptr, nullptr, &tv) <= 0) continue;
            const Socket c = accept(listener, nullptr, nullptr);
            if (c == kNoSocket) continue;
#ifdef _WIN32
            DWORD ms = 2000;
            setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&ms), sizeof ms);
#else
            timeval to{2, 0};
            setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &to, sizeof to);
#endif
            serve(c);
            close_socket(c);
        }
    }
#ifdef _WIN32
    static int receive(Socket c, unsigned char* buf, int cap) { return recv(c, reinterpret_cast<char*>(buf), cap, 0); }
    static void reply(Socket c, const void* data, size_t n) { send(c, static_cast<const char*>(data), static_cast<int>(n), 0); }
#else
    static int receive(Socket c, unsigned char* buf, int cap) { return static_cast<int>(recv(c, buf, static_cast<size_t>(cap), 0)); }
    static void reply(Socket c, const void* data, size_t n) { (void)send(c, data, n, MSG_NOSIGNAL); }
#endif
    static std::string text4(const unsigned char* p) {
        char t[INET_ADDRSTRLEN] = {};
        inet_ntop(AF_INET, p, t, sizeof t);
        return t;
    }
    void serve(Socket c) {
        unsigned char b[8192];
        int n = receive(c, b, sizeof b);
        if (n <= 0) return;
        if (b[0] == 5) {   // SOCKS 5: no authentication, then CONNECT with an address or a name
            const unsigned char ok[2] = {5, 0};
            reply(c, ok, 2);
            n = receive(c, b, sizeof b);
            std::string target = "?";
            int at = 0;
            if (n > 4 && b[3] == 1 && n >= 10) {
                target = text4(b + 4);
                at = 8;
            } else if (n > 4 && b[3] == 4 && n >= 22) {
                char t[INET6_ADDRSTRLEN] = {};
                inet_ntop(AF_INET6, b + 4, t, sizeof t);
                target = "[" + std::string(t) + "]";
                at = 20;
            } else if (n > 4 && b[3] == 3 && n >= 7 + b[4]) {
                target = "name " + std::string(reinterpret_cast<char*>(b + 5), b[4]);
                at = 5 + b[4];
            }
            if (at) target += ":" + std::to_string(b[at] << 8 | b[at + 1]);
            note("socks5 " + target);
            const unsigned char refused[10] = {5, 5, 0, 1, 0, 0, 0, 0, 0, 0};
            reply(c, refused, sizeof refused);
            return;
        }
        if (b[0] == 0x16) {   // a TLS ClientHello: a client that took this for the server
            note("tls sni " + server_name(read_hello(c, std::string(reinterpret_cast<char*>(b), static_cast<size_t>(n)))));
            return;
        }
        if (b[0] == 4 && n >= 9) {   // SOCKS 4: port, IPv4 address (0.0.0.x and a name after the user id: 4a)
            const std::string at_port = ":" + std::to_string(b[2] << 8 | b[3]);
            const auto* user = static_cast<const unsigned char*>(std::memchr(b + 8, 0, static_cast<size_t>(n - 8)));
            if (b[4] == 0 && b[5] == 0 && b[6] == 0 && b[7] != 0 && user && user + 1 < b + n)
                note("socks4a " + std::string(reinterpret_cast<const char*>(user + 1),
                                              strnlen(reinterpret_cast<const char*>(user + 1), static_cast<size_t>(b + n - user - 1))) +
                     at_port);
            else
                note("socks4 " + text4(b + 4) + at_port);
            const unsigned char refused[8] = {0, 0x5B, 0, 0, 0, 0, 0, 0};
            reply(c, refused, sizeof refused);
            return;
        }
        std::string head(reinterpret_cast<char*>(b), static_cast<size_t>(n));
        while (head.find("\r\n\r\n") == std::string::npos && head.size() < 16384) {
            n = receive(c, b, sizeof b);
            if (n <= 0) break;
            head.append(reinterpret_cast<char*>(b), static_cast<size_t>(n));
        }
        const std::string line = head.substr(0, head.find("\r\n"));
        note("request " + line.substr(0, line.rfind(" HTTP/")));
        for (size_t at = head.find("\r\n"); at != std::string::npos && at + 2 < head.size(); at = head.find("\r\n", at + 2)) {
            const std::string h = head.substr(at + 2, head.find("\r\n", at + 2) - at - 2);
            if (h.size() > 5 && (h.compare(0, 5, "Host:") == 0 || h.compare(0, 5, "host:") == 0)) {
                const size_t v = h.find_first_not_of(' ', 5);
                note("host " + (v == std::string::npos ? std::string() : h.substr(v)));
                break;
            }
        }
        if (line.starts_with("CONNECT ")) {
            const char* ok = "HTTP/1.1 200 Connection established\r\n\r\n";
            reply(c, ok, std::strlen(ok));
            note("sni " + server_name(read_hello(c, {})));
            return;
        }
        const char* no = "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        reply(c, no, std::strlen(no));
    }
    // One TLS record, the ClientHello: its 5-byte header says how long it is.
    static std::string read_hello(Socket c, std::string hello) {
        unsigned char b[8192];
        while (hello.size() < 5 || hello.size() < 5 + (static_cast<size_t>(static_cast<unsigned char>(hello[3])) << 8 |
                                                       static_cast<unsigned char>(hello[4]))) {
            const int n = receive(c, b, sizeof b);
            if (n <= 0) break;
            hello.append(reinterpret_cast<char*>(b), static_cast<size_t>(n));
        }
        return hello;
    }
    // The server_name extension of a TLS ClientHello (RFC 8446 4.1.2, RFC 6066 3).
    static std::string server_name(const std::string& s) {
        const auto* p = reinterpret_cast<const unsigned char*>(s.data());
        const size_t n = s.size();
        const auto u16 = [&](size_t i) { return i + 1 < n ? static_cast<size_t>(p[i] << 8 | p[i + 1]) : size_t{0}; };
        if (n < 44 || p[0] != 0x16 || p[5] != 1) return "(no ClientHello)";
        size_t i = 5 + 4 + 2 + 32;   // record header, handshake header, version, random
        i += 1 + p[i];               // session id
        i += 2 + u16(i);             // cipher suites
        if (i >= n) return "(short)";
        i += 1 + p[i];               // compression methods
        const size_t end = std::min(n, i + 2 + u16(i));
        for (i += 2; i + 4 <= end;) {
            const size_t type = u16(i), len = u16(i + 2);
            if (type == 0 && i + 9 <= end) return std::string(reinterpret_cast<const char*>(p + i + 9), std::min(u16(i + 7), end - i - 9));
            i += 4 + len;
        }
        return "(no server name)";
    }
};

std::string joined(const std::vector<std::string>& v) {
    std::string s;
    for (const std::string& x : v) s += (s.empty() ? "" : " | ") + x;
    return s;
}

// What the recorder saw is what it was asked for, once or more: WinHTTP tries a failed TLS handshake once more.
bool same_requests(const std::vector<std::string>& seen, const std::vector<std::string>& want) {
    if (want.empty() || seen.empty() || seen.size() % want.size() != 0) return seen == want;
    for (size_t i = 0; i < seen.size(); ++i)
        if (seen[i] != want[i % want.size()]) return false;
    return true;
}

// aia_tls_server.py on 127.0.0.2: a TLS server whose certificate's issuer, OCSP and CRL URLs lead to `logger_port`
// on 127.0.0.1. port 0: it did not start (first_line says why).
struct TlsHelper {
    std::FILE* pipe = nullptr;
    uint16_t port = 0;
    std::string first_line;
    std::vector<std::string> lines;
    static std::string trimmed(const char* s) {
        std::string t(s);
        while (!t.empty() && (t.back() == '\n' || t.back() == '\r')) t.pop_back();
        return t;
    }
    explicit TlsHelper(uint16_t logger_port) {
        const std::string cmd = "\"" + g_python + "\" -I \"" MEDIA_TEST_DIR "/tls_server.py\" 127.0.0.2 " + std::to_string(logger_port) +
                                " aia.test 2>&1";
#ifdef _WIN32
        // cmd.exe /c drops the first and the last quote of a line that holds more than two: one more pair for it.
        pipe = _popen(("\"" + cmd + "\"").c_str(), "rb");
#else
        pipe = popen(cmd.c_str(), "r");
#endif
        char line[512];
        if (!pipe || !std::fgets(line, sizeof line, pipe)) return;
        first_line = trimmed(line);
        if (first_line.starts_with("ready ")) port = static_cast<uint16_t>(std::atoi(first_line.c_str() + 6));
    }
    // Ends the helper (a connection that starts with "STOP") and gives its lines.
    const std::vector<std::string>& stop() {
        if (!pipe) return lines;
        if (port) {
            const Socket s = socket(AF_INET, SOCK_STREAM, 0);
            sockaddr_in a{};
            a.sin_family = AF_INET;
            a.sin_addr.s_addr = htonl(0x7F000002);
            a.sin_port = htons(port);
            if (s != kNoSocket && connect(s, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0) Recorder::reply(s, "STOP", 4);
            if (s != kNoSocket) close_socket(s);
        }
        char line[512];
        while (std::fgets(line, sizeof line, pipe)) lines.push_back(trimmed(line));
#ifdef _WIN32
        _pclose(pipe);
#else
        pclose(pipe);
#endif
        pipe = nullptr;
        return lines;
    }
    ~TlsHelper() { stop(); }
};

// A resolver that does not answer until the gate opens (at most 5 s): lookups that outlive their wait.
struct LookupGate {
    struct State {
        std::mutex mu;
        std::condition_variable cv;
        bool open = false;
    };
    std::shared_ptr<State> st = std::make_shared<State>();
    Resolver resolver() const {
        return [st = st](const std::string&) -> std::optional<std::vector<IpAddress>> {
            std::unique_lock lock(st->mu);
            st->cv.wait_for(lock, std::chrono::seconds(5), [&] { return st->open; });
            return std::nullopt;
        };
    }
    void release() {
        {
            std::lock_guard lock(st->mu);
            st->open = true;
        }
        st->cv.notify_all();
    }
    ~LookupGate() { release(); }
};

#ifndef _WIN32
// The proxy variables libcurl reads, cleared for a test and put back after it.
struct ProxyEnv {
    static constexpr const char* kNames[] = {"http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY",
                                             "all_proxy",  "ALL_PROXY",  "no_proxy",    "NO_PROXY"};
    std::map<std::string, std::string> saved;
    ProxyEnv() {
        for (const char* n : kNames) {
            if (const char* v = std::getenv(n)) saved[n] = v;
            unsetenv(n);
        }
    }
    ~ProxyEnv() {
        for (const char* n : kNames) unsetenv(n);
        for (const auto& [k, v] : saved) setenv(k.c_str(), v.c_str(), 1);
    }
    static void clear() {
        for (const char* n : kNames) unsetenv(n);
    }
};
#endif

void guarded() {
#ifndef _WIN32
    ProxyEnv env;   // the machine's own proxy settings must not decide these cases
#endif
    PictureServer priv("127.0.0.1"), pub("127.0.0.2");
    Recorder rec;
    expect(priv.port != 0 && pub.port != 0 && rec.port != 0,
           "the picture servers started on 127.0.0.1 and 127.0.0.2, the recorder on 127.0.0.1");
    priv.to = pub.to = priv.port;
    const std::string P = std::to_string(priv.port), Q = std::to_string(pub.port), R = std::to_string(rec.port);
    LogLines logs;
    FetchConfig base;
    base.limits.phase_ms = 3000;
    base.limits.total_ms = 6000;
    base.limits.failure_ms = 0;   // every case downloads anew
    // far.test and six.test stand for hosts on the internet that only a proxy is asked for (WinHTTP sends a request
    // for a loopback address direct whatever its proxy settings, so a proxied hop's checked address is not one)
    base.tests.public_addresses = "127.0.0.2,203.0.113.7";
    base.tests.hosts = {"evil.test=127.0.0.1", "pictures.test=127.0.0.2", "mixed.test=127.0.0.2,127.0.0.1",
                      "xn--bcher-kva.test=127.0.0.2", "ghost.test=", "slow.test=timeout", "far.test=203.0.113.7",
                      "six.test=2606:4700:4700::1111"};
    base.log = logs.sink();
    struct Case {
        std::string url, says;   // says: the error holds this (the whole sentence where the spelling is fixed)
    };
    const std::string tail = kTail;
    const std::string fullwidth_localhost =
        "\xEF\xBD\x8C\xEF\xBD\x8F\xEF\xBD\x83\xEF\xBD\x81\xEF\xBD\x8C\xEF\xBD\x88\xEF\xBD\x8F\xEF\xBD\x93\xEF\xBD\x94";
    {
        UrlFetcher f(base);
        // private addresses in the spellings a URL can carry; the server on 127.0.0.1 sees none of them
        const Case refused[] = {
            {"http://127.0.0.1:" + P + "/pic.png", "127.0.0.1 is not a public address" + tail},
            {"http://localhost:" + P + "/pic.png", "localhost names this machine, not a public address" + tail},
            {"http://" + fullwidth_localhost + ":" + P + "/pic.png", "localhost names this machine, not a public address" + tail},
            {"http://[::ffff:127.0.0.1]:" + P + "/pic.png", " is not a public address" + tail},
            {"http://2130706433:" + P + "/pic.png", " is not a public address" + tail},
            {"http://127.1:" + P + "/pic.png", " is not a public address" + tail},
            {"http://0x7f.0.0.1:" + P + "/pic.png", " is not a public address" + tail},
            {"http://%31%32%37.0.0.1:" + P + "/pic.png", ""},   // Linux reads 127.0.0.1, Windows refuses the '%'
            {"http://[::1]:" + P + "/pic.png", "::1 is not a public address" + tail},
            {"http://0.0.0.0:" + P + "/pic.png", "0.0.0.0 is not a public address" + tail},
            {"http://evil.test:" + P + "/pic.png", "evil.test does not lead to a public address" + tail},
            {"http://mixed.test:" + P + "/pic.png", "mixed.test does not lead to a public address" + tail},
        };
        for (const Case& c : refused) {
            const auto r = f.get(c.url);
            expect(!r && r.error().message.find(c.says) != std::string::npos, "%s refused: %s", c.url.c_str(),
                   got_text(r).c_str());
        }
        expect(priv.total() == 0, "no request reached 127.0.0.1 (%d did)", priv.total());
        const auto evil = f.get("http://evil.test:" + P + "/pic.png");
        expect(!evil && evil.error().message.find("127.0.0.1") == std::string::npos && logs.has("evil.test", "127.0.0.1"),
               "the client is told the kind of address, the log the address: %s", got_text(evil).c_str());
        // a public host (127.0.0.2 here), by address, by a name only the guard knows (the request is held to the
        // checked address, and the Host line stays the URL's), by an international name (sent in its ASCII form),
        // and its relative redirect
        auto r = f.get("http://127.0.0.2:" + Q + "/pic.png");
        expect(r && got_text(r) == "a picture", "a public address is fetched: %s", got_text(r).c_str());
        r = f.get("http://pictures.test:" + Q + "/pic.png");
        expect(r && got_text(r) == "a picture" && pub.host() == "pictures.test:" + Q,
               "a name is fetched from its checked address, Host %s: %s", pub.host().c_str(), got_text(r).c_str());
        r = f.get("http://b\xC3\xBC" "cher.test:" + Q + "/pic.png");
        expect(r && got_text(r) == "a picture" && pub.host() == "xn--bcher-kva.test:" + Q,
               "an international name is fetched in its ASCII form, Host %s: %s", pub.host().c_str(),
               got_text(r).c_str());
        r = f.get("http://127.0.0.2:" + Q + "/to-public");
        expect(r && got_text(r) == "a picture", "a redirect between public hops is followed: %s", got_text(r).c_str());
        r = f.get("http://2130706434:" + Q + "/pic.png");   // 127.0.0.2 spelled as one number
        expect(kWindows ? !r && got_text(r).find("an IPv4 address in an unusual spelling") != std::string::npos
                        : r && got_text(r) == "a picture",
               "an unusual IPv4 spelling is %s: %s", kWindows ? "refused (WinHTTP would send it as written)"
                                                                           : "fetched (libcurl sends a.b.c.d)",
               got_text(r).c_str());
        // redirects from the public host to private places: refused on their hop
        const Case hops[] = {
            {"http://127.0.0.2:" + Q + "/to-private", "a redirect leads to 127.0.0.1, not a public address" + tail},
            {"http://127.0.0.2:" + Q + "/to-localhost", "a redirect leads to localhost, which names this machine, not a public address" + tail},
            {"http://127.0.0.2:" + Q + "/to-evil",
             "a redirect leads to evil.test, which does not lead to a public address" + tail},
            {"http://127.0.0.2:" + Q + "/to-mapped", ", not a public address" + tail},
            {"http://127.0.0.2:" + Q + "/to-metadata",
             "a redirect leads to 169.254.169.254, not a public address" + tail},
        };
        for (const Case& c : hops) {
            const auto x = f.get(c.url);
            expect(!x && x.error().message.find(c.says) != std::string::npos && x.error().message.starts_with("a redirect leads to"),
                   "%s refused on its hop: %s", c.url.c_str(), got_text(x).c_str());
        }
        expect(priv.total() == 0, "no redirect reached 127.0.0.1 (%d did)", priv.total());
    }
    {
        // A request that ends up at another address than the checked one (the pin): Windows reads the address back
        // after sending, so the one request reaches it and the answer is refused; Linux refuses at connect.
        FetchConfig moved = base;
        moved.tests.pin = "127.0.0.1";
        UrlFetcher f(moved);
        const int before = priv.count("/pic.png");
        const auto r = f.get("http://pictures.test:" + P + "/pic.png");
        expect(!r && got_text(r) == "pictures.test does not lead to a public address" + tail &&
                   priv.count("/pic.png") - before == (kWindows ? 1 : 0) && logs.has("pictures.test", "127.0.0.1"),
               "a connection to an address that was not checked is refused (%d request reached it): %s",
               priv.count("/pic.png") - before, got_text(r).c_str());
    }
    {
        // this machine's own addresses and on-link prefixes (given in place of the system's list)
        FetchConfig own = base;
        own.tests.public_addresses = "127.0.0.2,127.0.0.3,127.0.9.5";
        own.tests.local = {"127.0.0.3/32", "127.0.9.1/24"};
        own.tests.hosts.push_back("own.test=127.0.0.3");
        UrlFetcher f(own);
        const Case refused[] = {
            {"http://127.0.0.3:" + Q + "/pic.png", "127.0.0.3 is not a public address" + tail},
            {"http://own.test:" + Q + "/pic.png", "own.test does not lead to a public address" + tail},
            {"http://127.0.9.5:" + Q + "/pic.png", "127.0.9.5 is not a public address" + tail},
        };
        for (const Case& c : refused) {
            const auto x = f.get(c.url);
            expect(!x && x.error().message == c.says, "%s refused: %s", c.url.c_str(), got_text(x).c_str());
        }
        expect(logs.has("127.0.0.3 ->", "an address of this machine") && logs.has("own.test ->", "an address of this machine") &&
                   logs.has("127.0.9.5 ->", "an address on this machine's local network"),
               "the log tells this machine's address from its local network");
        const auto ok = f.get("http://pictures.test:" + Q + "/pic.png");
        expect(ok && got_text(ok) == "a picture", "with this machine's list a public name is still fetched: %s",
               got_text(ok).c_str());
    }
    {
        // no list of this machine's networks (the system gave none): nothing counts as public, nothing is fetched
        FetchConfig blind = base;
        blind.tests.local = {"unavailable"};
        UrlFetcher f(blind);
        const int pub0 = pub.total();
        const auto r = f.get("http://pictures.test:" + Q + "/pic.png");
        expect(!r && got_text(r) == "pictures.test does not lead to a public address" + tail && pub.total() == pub0 &&
                   logs.has("pictures.test ->", "network list is unavailable"),
               "without this machine's network list a public name is refused: %s", got_text(r).c_str());
    }
    {
        // with every address allowed the same private URL and redirect are fetched
        FetchConfig open = base;
        open.allow_private = true;
        UrlFetcher f(open);
        auto r = f.get("http://127.0.0.1:" + P + "/pic.png");
        auto rd = f.get("http://127.0.0.2:" + Q + "/to-private");
        expect(r && rd && got_text(r) == "a picture" && got_text(rd) == "a picture",
               "allow_private fetches 127.0.0.1 and a redirect there: %s / %s", got_text(r).c_str(),
               got_text(rd).c_str());
    }
    {
        // Through a proxy (the server on 127.0.0.1; its own address is the owner's choice): the URL's host is checked
        // as written and by this machine's lookup, before anything is sent to the proxy, and plain http is held to the
        // checked address (the request line names it; the Host line, the name)
        FetchConfig proxied = base;
        proxied.tests.proxy = "127.0.0.1:" + P;
        UrlFetcher f(proxied);
        const int pic0 = priv.count("/pic.png");
        auto r = f.get("http://far.test:" + Q + "/pic.png");
        expect(r && got_text(r) == "a picture" && priv.count("/pic.png") == pic0 + 1 && priv.host() == "far.test:" + Q,
               "a public name goes through the proxy, Host %s: %s", priv.host().c_str(), got_text(r).c_str());
        const int before = priv.total();
        const Case refused[] = {
            {"http://10.1.2.3/pic.png", "10.1.2.3 is not a public address" + tail},
            {"http://localhost/pic.png", "localhost names this machine, not a public address" + tail},
            {"http://" + fullwidth_localhost + "/pic.png", "localhost names this machine, not a public address" + tail},
            {"http://evil.test/pic.png", "evil.test does not lead to a public address" + tail},
            {"http://ghost.test/pic.png", "ghost.test could not be resolved here (no address), so its addresses could not be checked" + tail},
            {"http://slow.test/pic.png",
             "slow.test could not be resolved here (no answer within 3 s), so its addresses could not be checked" + tail},
        };
        for (const Case& c : refused) {
            const auto x = f.get(c.url);
            expect(!x && x.error().message == c.says, "through the proxy %s refused: %s", c.url.c_str(),
                   got_text(x).c_str());
        }
        expect(priv.total() == before, "the refused URLs were not sent to the proxy");
        const auto m = f.get("http://far.test:" + Q + "/to-metadata");
        expect(!m && m.error().message == "a redirect leads to 169.254.169.254, not a public address" + tail &&
                   priv.total() == before + 1,
               "through the proxy a redirect to the metadata address is refused on its hop: %s", got_text(m).c_str());
    }
    {
        // What a proxy is asked for (the recorder): plain http names the checked address in the request line, IPv6 in
        // brackets; https on Linux names it as the CONNECT target, on Windows the URL's name (WinHTTP's CONNECT cannot
        // be told otherwise); SNI is the name either way
        FetchConfig proxied = base;
        proxied.tests.proxy = "127.0.0.1:" + R;
        proxied.limits.phase_ms = 2000;
        UrlFetcher f(proxied);
        struct Want {
            std::string url;
            std::vector<std::string> seen;
        };
        const Want wants[] = {
            {"http://far.test:" + Q + "/pic.png", {"request GET http://203.0.113.7:" + Q + "/pic.png", "host far.test:" + Q}},
            {"http://six.test:" + Q + "/pic.png",
             {"request GET http://[2606:4700:4700::1111]:" + Q + "/pic.png", "host six.test:" + Q}},
            {"https://far.test:" + Q + "/pic.png",
             {kWindows ? "request CONNECT far.test:" + Q : "request CONNECT 203.0.113.7:" + Q,
              kWindows ? "host far.test:" + Q : "host 203.0.113.7:" + Q, "sni far.test"}},
            {"https://six.test/pic.png",
             {kWindows ? "request CONNECT six.test:443" : "request CONNECT [2606:4700:4700::1111]:443",
              kWindows ? "host six.test:443" : "host [2606:4700:4700::1111]:443", "sni six.test"}},
        };
        for (const Want& w : wants) {
            rec.take();
            const auto x = f.get(w.url);
            const std::vector<std::string> seen = rec.take();
            expect(!x && same_requests(seen, w.seen), "through the proxy %s asks for: %s (want %s; %s)", w.url.c_str(),
                   joined(seen).c_str(), joined(w.seen).c_str(), got_text(x).c_str());
        }
    }
    {
        // https direct: held to the checked address (Windows: WINHTTP_OPTION_RESOLUTION_HOSTNAME, as the system cannot
        // resolve the test's names; Linux: the name given to libcurl), the name as SNI
        Recorder server(0x7F000002);
        FetchConfig l = base;
        l.limits.phase_ms = 2000;
        UrlFetcher f(l);
        const auto x = f.get("https://pictures.test:" + std::to_string(server.port) + "/pic.png");
        const std::vector<std::string> seen = server.take();
        expect(server.port != 0 && !x && same_requests(seen, {"tls sni pictures.test"}),
               "https to a name reaches its checked address with the name as SNI: %s (%s)", joined(seen).c_str(),
               got_text(x).c_str());
    }
    {
        // The certificate check fetches nothing a certificate names: a server on 127.0.0.2 whose certificate's issuer,
        // OCSP and CRL URLs lead to the picture server on 127.0.0.1, which Windows would ask by itself. The same with
        // every address allowed.
        TlsHelper tls(priv.port);
        expect(tls.port != 0, "the TLS helper (aia_tls_server.py) started: %s", tls.first_line.c_str());
        if (tls.port) {
            const int before = priv.total();
            const std::string tls_failed = "the TLS connection failed (certificate or protocol)";
            FetchConfig l = base;
            l.tests.hosts.push_back("aia.test=127.0.0.2");
            UrlFetcher f(l);
            const auto named = f.get("https://aia.test:" + std::to_string(tls.port) + "/pic.png");
            FetchConfig o = l;
            o.allow_private = true;
            UrlFetcher g(o);
            const auto open = g.get("https://127.0.0.2:" + std::to_string(tls.port) + "/pic.png");
            const std::vector<std::string>& lines = tls.stop();
            const bool sni = std::find(lines.begin(), lines.end(), "sni aia.test") != lines.end();
            expect(!named && got_text(named) == tls_failed && !open && got_text(open) == tls_failed && sni,
                   "a certificate of an unknown issuer fails the TLS check: %s / %s (helper: %s)",
                   got_text(named).c_str(), got_text(open).c_str(), joined(lines).c_str());
            expect(priv.total() == before, "its certificate URLs on 127.0.0.1 were not fetched (%d requests)",
                   priv.total() - before);
        }
    }
    {
        // A refusal because a lookup did not answer in time is not kept as the URL's answer (the next request looks
        // again); one because a name leads to a private address is. Through a proxy, so Linux looks names up too.
        FetchConfig keep = base;
        keep.limits.failure_ms = 60'000;
        keep.tests.proxy = "127.0.0.1:" + P;
        UrlFetcher f(keep);
        for (int i = 0; i < 2; ++i) {
            (void)f.get("http://slow.test/pic.png");
            (void)f.get("http://evil.test/pic.png");
        }
        const FetchStats st = f.stats();
        expect(st.downloads == 3 && st.failure_hits == 1,
               "a lookup without an answer is tried again, a private name's refusal kept (%llu downloads, %llu "
               "kept answers)",
               static_cast<unsigned long long>(st.downloads), static_cast<unsigned long long>(st.failure_hits));
    }
#ifndef _WIN32
    {
        // The proxy from the environment, by libcurl's rules: http_proxy takes the name to the proxy; no_proxy sends
        // the hop direct, to the checked address
        setenv("http_proxy", ("http://127.0.0.1:" + P).c_str(), 1);
        UrlFetcher f(base);
        const int priv0 = priv.count("/pic.png"), pub0 = pub.count("/pic.png");
        auto r = f.get("http://pictures.test:" + Q + "/pic.png");
        expect(r && priv.count("/pic.png") == priv0 + 1 && pub.count("/pic.png") == pub0,
               "http_proxy from the environment takes the request: %s", got_text(r).c_str());
        setenv("no_proxy", "pictures.test", 1);
        UrlFetcher d(base);
        r = d.get("http://pictures.test:" + Q + "/pic.png");
        expect(r && priv.count("/pic.png") == priv0 + 1 && pub.count("/pic.png") == pub0 + 1,
               "no_proxy sends the hop direct: %s", got_text(r).c_str());
        setenv("no_proxy", "evil.test", 1);
        UrlFetcher e(base);
        r = e.get("http://evil.test:" + P + "/pic.png?direct");
        expect(!r && r.error().message == "evil.test does not lead to a public address" + tail &&
                   priv.count("/pic.png") == priv0 + 1,
               "direct by no_proxy, the address is checked where it connects: %s", got_text(r).c_str());
        // a direct hop (127.0.0.2 is in no_proxy) that redirects to a proxied one: the second hop is checked and held
        // as a proxied hop
        ProxyEnv::clear();
        setenv("http_proxy", ("http://127.0.0.1:" + R).c_str(), 1);
        setenv("no_proxy", "127.0.0.2", 1);
        UrlFetcher g(base);
        rec.take();
        const int to0 = pub.count("/to-pictures");
        r = g.get("http://127.0.0.2:" + Q + "/to-pictures");
        std::vector<std::string> seen = rec.take();
        const std::vector<std::string> want = {"request GET http://127.0.0.2:" + Q + "/pic.png", "host pictures.test:" + Q};
        expect(!r && pub.count("/to-pictures") == to0 + 1 && seen == want,
               "a direct hop's redirect to a proxied hop: the proxy is asked for %s (want %s): %s",
               joined(seen).c_str(), joined(want).c_str(), got_text(r).c_str());
        // SOCKS: the target is the checked address for every kind (socks5h and socks4a would take a name, socks5 and
        // socks4 make libcurl resolve one itself); a name this machine cannot resolve never reaches the proxy
        struct Socks {
            const char* proxy;
            std::string url, want;
        };
        const Socks socks[] = {
            {"socks5h", "http://pictures.test:" + Q + "/pic.png", "socks5 127.0.0.2:" + Q},
            {"socks5h", "https://pictures.test:" + Q + "/pic.png", "socks5 127.0.0.2:" + Q},
            {"socks5", "http://pictures.test:" + Q + "/pic.png", "socks5 127.0.0.2:" + Q},
            {"socks4", "http://pictures.test:" + Q + "/pic.png", "socks4 127.0.0.2:" + Q},
            {"socks4a", "https://pictures.test:" + Q + "/pic.png", "socks4a 127.0.0.2:" + Q},   // the address as the name
            {"socks5h", "https://six.test/pic.png", "socks5 name 2606:4700:4700::1111:443"},
            {"socks4", "http://ghost.test/pic.png", ""},
        };
        for (const Socks& s : socks) {
            ProxyEnv::clear();
            setenv("all_proxy", (std::string(s.proxy) + "://127.0.0.1:" + R).c_str(), 1);
            UrlFetcher k(base);
            rec.take();
            const auto x = k.get(s.url);
            seen = rec.take();
            const bool ok = s.want.empty() ? seen.empty() && got_text(x).find("could not be resolved here") != std::string::npos
                                           : seen == std::vector<std::string>{s.want};
            expect(!x && ok, "%s proxy for %s: %s (want %s): %s", s.proxy, s.url.c_str(), joined(seen).c_str(),
                   s.want.empty() ? "nothing" : s.want.c_str(), got_text(x).c_str());
        }
    }
#endif
    {
        // The name lookup's own limits (lookup_host, a resolver of the test's that does not answer): the wait is the
        // limit, not the resolver's time; lookups that outlive it keep their threads, at most 32 at once, and the
        // refusal for a full table is not kept as a URL's answer. Last, as it holds the table full for a while.
        LookupGate gate;
        bool transient = false;
        const double t0 = now_ms();
        const auto slow = lookup_host("slow.test", 300, &transient, gate.resolver());
        const double waited = now_ms() - t0;
        expect(!slow && slow.error().message == "no answer within 1 s" && transient && waited >= 290 && waited < 2000,
               "lookup_host gives up after its limit (%.0f ms for 300): %s", waited,
               slow ? "answered" : slow.error().message.c_str());
        int pending = 1;
        std::string full;
        for (; pending < 64 && waited < 2000; ++pending) {   // without the limit each would wait for the gate (5 s)
            const auto x = lookup_host("slow.test", 1, &transient, gate.resolver());
            if (!x && x.error().message.starts_with("too many")) {
                full = x.error().message;
                break;
            }
        }
        expect(pending <= 32 && !full.empty() && transient, "lookup_host refuses beyond 32 lookups waiting (%d): %s",
               pending, full.c_str());
        FetchConfig keep = base;
        keep.limits.failure_ms = 60'000;
        keep.tests.proxy = "127.0.0.1:" + P;
        UrlFetcher f(keep);
        const auto a = f.get("http://busy.test/pic.png"), b = f.get("http://busy.test/pic.png");
        expect(!a && !b && got_text(b).find("too many name lookups are waiting") != std::string::npos && f.stats().failure_hits == 0 &&
                   f.stats().downloads == 2,
               "a full lookup table refuses a name, and the refusal is not kept: %s", got_text(b).c_str());
        gate.release();
        bool again = false;
        const Resolver instant = [](const std::string&) { return std::optional<std::vector<IpAddress>>(std::vector<IpAddress>{IpAddress{}}); };
        for (int i = 0; i < 100 && !again; ++i) {
            again = lookup_host("quick.test", 1000, nullptr, instant).has_value();
            if (!again) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        expect(again, "once the resolver answers, lookups are taken again");
    }
}

}  // namespace

void test_guarded() {
    Section s{"guarded fetches",
              "private places refused before a request, on a redirect hop and through a proxy; requests held to the checked address; "
              "no certificate URL fetched; lookup limits"};
    guarded();
}

}  // namespace nibbler::media::test
