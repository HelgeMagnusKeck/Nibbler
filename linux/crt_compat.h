// crt_compat.h - Linux port: the few Microsoft C runtime names the sources use, mapped to their POSIX equivalents.
// Force-included on Linux by CMakeLists.txt (-include), never on Windows. Only names of the CRT live here; Win32 API
// calls are ported where they are used.
#pragma once
#ifndef _WIN32
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <string>
#include <strings.h>
#include <alloca.h>

// _wfopen(path.c_str(), L"rb"): on Linux path::c_str() is a narrow (UTF-8) string; the mode stays a wide literal.
inline std::FILE* _wfopen(const char* path, const wchar_t* mode) {
    char m[16];
    size_t i = 0;
    for (; mode[i] && i + 1 < sizeof m; ++i) m[i] = static_cast<char>(mode[i]);
    m[i] = '\0';
    return std::fopen(path, m);
}
inline int _fseeki64(std::FILE* f, long long off, int whence) { return fseeko(f, static_cast<off_t>(off), whence); }
inline long long _ftelli64(std::FILE* f) { return static_cast<long long>(ftello(f)); }
inline int _putenv_s(const char* name, const char* value) { return setenv(name, value, 1); }
inline int _strnicmp(const char* a, const char* b, size_t n) { return strncasecmp(a, b, n); }
inline int _stricmp(const char* a, const char* b) { return strcasecmp(a, b); }
#ifndef _alloca
#define _alloca alloca
#endif
#endif
