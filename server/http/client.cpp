// client.cpp - client.h with a non-blocking socket, so that every step ends when the time is over.
#include "server/http/client.h"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <mstcpip.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#endif

#include <algorithm>
#include <chrono>
#include <format>

namespace nibbler::http {

namespace {

using Clock = std::chrono::steady_clock;

constexpr size_t kMaxAnswer = 1 << 20;

#ifdef _WIN32
struct Socket {
    SOCKET s = INVALID_SOCKET;
    WSADATA wsa{};
    const bool up = WSAStartup(MAKEWORD(2, 2), &wsa) == 0;

    bool open(int family) {
        s = up ? socket(family, SOCK_STREAM, IPPROTO_TCP) : INVALID_SOCKET;
        if (s == INVALID_SOCKET) return false;
        // Windows asks a closed port again and again for two seconds before it says that nobody is there.
        TCP_INITIAL_RTO_PARAMETERS once{TCP_INITIAL_RTO_UNSPECIFIED_RTT, TCP_INITIAL_RTO_NO_SYN_RETRANSMISSIONS};
        DWORD n = 0;
        WSAIoctl(s, SIO_TCP_INITIAL_RTO, &once, sizeof once, nullptr, 0, &n, nullptr, nullptr);
        u_long on = 1;
        return ioctlsocket(s, FIONBIO, &on) == 0;
    }
    ~Socket() {
        if (s != INVALID_SOCKET) closesocket(s);
        if (up) WSACleanup();
    }
    static bool later() { return WSAGetLastError() == WSAEWOULDBLOCK; }
    static int poll(pollfd& p, int ms) { return WSAPoll(&p, 1, ms); }
};
constexpr int kNoSignal = 0;
#else
struct Socket {
    int s = -1;

    bool open(int family) {
        s = socket(family, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, IPPROTO_TCP);
        return s >= 0;
    }
    ~Socket() {
        if (s >= 0) close(s);
    }
    static bool later() { return errno == EAGAIN || errno == EINPROGRESS || errno == EINTR; }
    static int poll(pollfd& p, int ms) { return ::poll(&p, 1, ms); }
};
constexpr int kNoSignal = MSG_NOSIGNAL;
#endif

// Whether the socket can be read (POLLIN) or written (POLLOUT) before the time is over. True also after an error: the
// next call on the socket has it.
bool ready(const Socket& socket, short what, Clock::time_point end) {
    const auto left = std::chrono::ceil<std::chrono::milliseconds>(end - Clock::now()).count();
    pollfd p{socket.s, what, 0};
    return left > 0 && Socket::poll(p, static_cast<int>(left)) > 0;
}

// Its length, or 0 if the text is no address.
int make_address(const std::string& text, uint16_t port, sockaddr_storage& where) {
    auto& v4 = reinterpret_cast<sockaddr_in&>(where);
    auto& v6 = reinterpret_cast<sockaddr_in6&>(where);
    if (inet_pton(AF_INET, text.c_str(), &v4.sin_addr) == 1) {
        v4.sin_family = AF_INET, v4.sin_port = htons(port);
        return sizeof v4;
    }
    if (inet_pton(AF_INET6, text.c_str(), &v6.sin6_addr) != 1) return 0;
    v6.sin6_family = AF_INET6, v6.sin6_port = htons(port);
    return sizeof v6;
}

}  // namespace

std::optional<std::string> get(std::string_view address, uint16_t port, std::string_view path, std::string_view api_key,
                               uint32_t timeout_ms) {
    const auto end = Clock::now() + std::chrono::milliseconds(timeout_ms);
    const bool several = address == "localhost" || address == "0.0.0.0" || address == "::";
    const std::string one(several ? "127.0.0.1" : address);
    sockaddr_storage where{};
    const int length = make_address(one, port, where);
    Socket socket;
    if (length == 0 || !socket.open(where.ss_family)) return std::nullopt;
    if (connect(socket.s, reinterpret_cast<const sockaddr*>(&where), static_cast<socklen_t>(length)) != 0 && !Socket::later())
        return std::nullopt;

    std::string question = std::format("GET {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n", path,
                                       where.ss_family == AF_INET6 ? std::format("[{}]:{}", one, port) : std::format("{}:{}", one, port));
    if (!api_key.empty()) question += std::format("Authorization: Bearer {}\r\n", api_key);
    question += "\r\n";
    for (std::string_view rest = question; !rest.empty();) {
        if (!ready(socket, POLLOUT, end)) return std::nullopt;
        const auto n = send(socket.s, rest.data(), static_cast<int>(rest.size()), kNoSignal);
        if (n > 0) rest.remove_prefix(static_cast<size_t>(n));
        else if (!Socket::later()) return std::nullopt;
    }
    std::string answer;
    for (char part[4096]; answer.size() < kMaxAnswer;) {
        if (!ready(socket, POLLIN, end)) return std::nullopt;
        const auto n = recv(socket.s, part, sizeof part, 0);
        if (n == 0) break;   // all of it: the server closes behind its answer
        if (n > 0) answer.append(part, static_cast<size_t>(n));
        else if (!Socket::later()) return std::nullopt;
    }
    const size_t head = answer.find("\r\n\r\n");
    if (!answer.starts_with("HTTP/1.1 200 ") || head == answer.npos) return std::nullopt;
    return answer.substr(head + 4);
}

}  // namespace nibbler::http
