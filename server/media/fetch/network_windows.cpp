// network_windows.cpp - names and networks as Windows knows them (network.h).
#include "server/media/fetch/network.h"

#include <winsock2.h>
#include <ws2tcpip.h>
#include <iphlpapi.h>
#include <windows.h>

#include <algorithm>
#include <mutex>

namespace nibbler::media {

namespace {

void sockets_ready() {   // getaddrinfo needs Winsock started; WSAStartup counts its callers, so once is enough
    static std::once_flag once;
    std::call_once(once, [] {
        WSADATA w;
        (void)WSAStartup(MAKEWORD(2, 2), &w);
    });
}

std::wstring widen(std::string_view s) {   // UTF-8 to UTF-16; empty for bytes that are not UTF-8
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n > 0 ? n : 0), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

}  // namespace

std::optional<std::vector<IpAddress>> resolve_name(const std::string& host) {
    std::vector<IpAddress> out;
    const auto add = [&](const sockaddr* sa, size_t len) {
        if (const auto a = address_of(sa, len); a && std::find(out.begin(), out.end(), *a) == out.end()) out.push_back(*a);
    };
    sockets_ready();
    const std::wstring w = widen(host);
    ADDRINFOW hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    ADDRINFOW* res = nullptr;
    if (w.empty() || GetAddrInfoW(w.c_str(), nullptr, &hints, &res) != 0) return std::nullopt;
    for (const ADDRINFOW* p = res; p; p = p->ai_next) add(p->ai_addr, p->ai_addrlen);
    FreeAddrInfoW(res);
    if (out.empty()) return std::nullopt;
    return out;
}

std::optional<std::string> ascii_host(std::string_view host) {
    if (std::all_of(host.begin(), host.end(), [](char c) { return static_cast<unsigned char>(c) < 0x80; }))
        return std::string(host);
    // Only a host goes in: characters that end or split a URL's authority would make it another one.
    if (host.find_first_of("/?#@:[]\\ ") != std::string_view::npos) return std::nullopt;
    const std::wstring w = widen(host);
    if (w.empty()) return std::nullopt;   // not UTF-8
    const int n = IdnToAscii(0, w.data(), static_cast<int>(w.size()), nullptr, 0);
    if (n <= 0) return std::nullopt;
    std::wstring out(static_cast<size_t>(n), L'\0');
    if (IdnToAscii(0, w.data(), static_cast<int>(w.size()), out.data(), n) != n) return std::nullopt;
    std::string ascii;
    for (const wchar_t c : out) {
        if (c >= 0x80 || c == 0) return std::nullopt;
        ascii += static_cast<char>(c);
    }
    return ascii;
}

std::optional<std::vector<LocalNetwork>> local_networks() {
    std::vector<LocalNetwork> out;
    constexpr ULONG kFlags = GAA_FLAG_SKIP_ANYCAST | GAA_FLAG_SKIP_MULTICAST | GAA_FLAG_SKIP_DNS_SERVER | GAA_FLAG_SKIP_FRIENDLY_NAME;
    ULONG size = 16 * 1024;
    std::vector<uint8_t> buf;
    ULONG rc = ERROR_BUFFER_OVERFLOW;
    for (int tries = 0; tries < 3 && rc == ERROR_BUFFER_OVERFLOW; ++tries) {   // adapters can appear between two calls
        buf.resize(size);
        rc = GetAdaptersAddresses(AF_UNSPEC, kFlags, nullptr, reinterpret_cast<IP_ADAPTER_ADDRESSES*>(buf.data()), &size);
    }
    if (rc != ERROR_SUCCESS && rc != ERROR_NO_DATA) return std::nullopt;
    if (rc == ERROR_SUCCESS)
        for (const IP_ADAPTER_ADDRESSES* ad = reinterpret_cast<const IP_ADAPTER_ADDRESSES*>(buf.data()); ad; ad = ad->Next)
            for (const IP_ADAPTER_UNICAST_ADDRESS* u = ad->FirstUnicastAddress; u; u = u->Next)
                if (const auto a = address_of(u->Address.lpSockaddr, static_cast<size_t>(u->Address.iSockaddrLength)))
                    out.push_back({*a, static_cast<int>(u->OnLinkPrefixLength)});
    // Routes without a next hop: on a link of this machine, also where no interface address carries the prefix.
    MIB_IPFORWARD_TABLE2* routes = nullptr;
    if (GetIpForwardTable2(AF_UNSPEC, &routes) != NO_ERROR) return std::nullopt;
    for (ULONG i = 0; i < routes->NumEntries; ++i) {
        const MIB_IPFORWARD_ROW2& r = routes->Table[i];
        const SOCKADDR_INET& hop = r.NextHop;
        const bool on_link = hop.si_family == AF_INET    ? hop.Ipv4.sin_addr.s_addr == 0
                             : hop.si_family == AF_INET6 ? IN6_IS_ADDR_UNSPECIFIED(&hop.Ipv6.sin6_addr)
                                                         : false;
        const SOCKADDR_INET& dest = r.DestinationPrefix.Prefix;
        const size_t len = dest.si_family == AF_INET6 ? sizeof(sockaddr_in6) : sizeof(sockaddr_in);
        if (const auto a = address_of(&dest, len); a && on_link)
            out.push_back({*a, static_cast<int>(r.DestinationPrefix.PrefixLength), true});
    }
    FreeMibTable(routes);
    return out;
}

}  // namespace nibbler::media
