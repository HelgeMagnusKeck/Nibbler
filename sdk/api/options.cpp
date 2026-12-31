// options.cpp - the options of one start: the kernel's table and what the user has set (kernel.h, class Options).
#include <charconv>

#include "sdk/api/kernel.h"

namespace nibbler {

namespace {

const Option* find(std::span<const Option> table, std::string_view name) {
    for (const Option& o : table)
        if (o.name == name) return &o;
    return nullptr;
}

template <class T>
bool number(std::string_view s, T& v) {
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    return r.ec == std::errc() && r.ptr == s.data() + s.size();
}

bool truth(std::string_view s, bool& v) {
    v = s == "on" || s == "true" || s == "1";
    return v || s == "off" || s == "false" || s == "0";
}

bool among(std::string_view choices, std::string_view s) {
    while (!choices.empty()) {
        const size_t bar = choices.find('|');
        if (choices.substr(0, bar) == s) return true;
        if (bar == std::string_view::npos) break;
        choices.remove_prefix(bar + 1);
    }
    return false;
}

}  // namespace

Result<> Options::set(std::string_view name, std::string_view value) {
    const Option* o = find(table_, name);
    if (!o) return fail("there is no option '{}'", name);
    int64_t i;
    double d;
    bool b;
    switch (o->kind) {
    case OptionKind::flag:
        if (!truth(value, b)) return fail("option '{}' is on or off, not '{}'", name, value);
        break;
    case OptionKind::integer:
        if (!number(value, i)) return fail("option '{}' takes a whole number, not '{}'", name, value);
        break;
    case OptionKind::real:
        if (!number(value, d)) return fail("option '{}' takes a number, not '{}'", name, value);
        break;
    case OptionKind::choice:
        if (!among(o->choices, value)) return fail("option '{}' is one of {}, not '{}'", name, o->choices, value);
        break;
    case OptionKind::text:
    case OptionKind::path:
        break;
    }
    for (Setting& s : set_)
        if (s.name == name) {
            s.value = value;
            return {};
        }
    set_.push_back({std::string(name), std::string(value)});
    return {};
}

bool Options::is_set(std::string_view name) const {
    for (const Setting& s : set_)
        if (s.name == name) return true;
    return false;
}

std::string_view Options::text(std::string_view name) const {
    for (const Setting& s : set_)
        if (s.name == name) return s.value;
    const Option* o = find(table_, name);
    return o ? o->def : std::string_view();
}

bool Options::flag(std::string_view name) const {
    bool b = false;
    truth(text(name), b);
    return b;
}

int64_t Options::integer(std::string_view name) const {
    int64_t i = 0;
    number(text(name), i);
    return i;
}

double Options::real(std::string_view name) const {
    double d = 0;
    number(text(name), d);
    return d;
}

}  // namespace nibbler
