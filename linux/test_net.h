// test_net.h - Linux port: the Winsock names the HTTP tests' own clients use (tests/net/support.h,
// tests/server/client.cpp, tests/server/fetch_tests.cpp), as POSIX sockets. Included in place of <winsock2.h> there,
// so the clients' code reads the same on both systems. Error codes keep their meaning: a receive timeout
// (SO_RCVTIMEO) is EAGAIN on Linux where Winsock says WSAETIMEDOUT.
#pragma once
#ifndef _WIN32
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>

using SOCKET = int;
using u_long = unsigned long;
#ifndef INVALID_SOCKET
#define INVALID_SOCKET (-1)
#define SOCKET_ERROR (-1)
#endif
#define SD_SEND SHUT_WR
#define WSAECONNRESET ECONNRESET
#define WSAECONNABORTED ECONNABORTED
#define WSAETIMEDOUT EAGAIN
#define WSAEWOULDBLOCK EWOULDBLOCK
#ifndef MAKEWORD
#define MAKEWORD(a, b) ((a) | ((b) << 8))
#endif

struct WSADATA {
    int unused;
};
// Writes to a connection the server has closed fail with EPIPE instead of killing the process (the tests do that on
// purpose).
inline int WSAStartup(int, WSADATA*) {
    signal(SIGPIPE, SIG_IGN);
    return 0;
}
inline int WSACleanup() { return 0; }
inline int WSAGetLastError() { return errno; }
inline int closesocket(SOCKET s) { return close(s); }
inline int ioctlsocket(SOCKET s, long cmd, u_long* arg) {
    int v = static_cast<int>(*arg);
    return ioctl(s, cmd, &v);
}

#endif
