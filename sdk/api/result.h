// result.h - how a function reports that it failed: one English sentence, no exceptions. Standard library only.
#pragma once

#include <expected>
#include <format>
#include <string>
#include <string_view>
#include <utility>

namespace nibbler {

// Whose fault it is; it decides the HTTP status.
enum class Fault : int {
    request,   // what was asked for cannot be done, now or later (400)
    busy,      // it can be done later (503)
    broken,    // something here does not work (500)
};

struct Error {
    std::string message;   // one sentence for a log or an HTTP reply
    Fault fault = Fault::request;
};

// The value, or why there is none.
template <class T = void>
using Result = std::expected<T, Error>;

// return fail("tensor {} has {} bytes, expected {}", name, got, want);
template <class... A>
[[nodiscard]] std::unexpected<Error> fail(std::format_string<A...> fmt, A&&... args) {
    return std::unexpected<Error>(Error{std::format(fmt, std::forward<A>(args)...)});
}

// return fail(Fault::busy, "the picture memory is full");
template <class... A>
[[nodiscard]] std::unexpected<Error> fail(Fault fault, std::format_string<A...> fmt, A&&... args) {
    return std::unexpected<Error>(Error{std::format(fmt, std::forward<A>(args)...), fault});
}

// Passes an error on with its place in front: "loading the head: <inner message>".
[[nodiscard]] inline std::unexpected<Error> fail_with(std::string_view context, const Error& inner) {
    return std::unexpected<Error>(Error{std::string(context) + ": " + inner.message, inner.fault});
}

}  // namespace nibbler

// Returns the error of `expr` (a Result) to the caller; a value is dropped.
#define NIBBLER_TRY(expr)                                                             \
    do {                                                                              \
        if (auto nibbler_try_ = (expr); !nibbler_try_)                                \
            return std::unexpected<::nibbler::Error>(std::move(nibbler_try_.error())); \
    } while (0)
