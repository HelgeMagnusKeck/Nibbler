// base_tests.cpp - the server's small helpers (server/base) and the JSON builder (sdk/json/builder.h).
#include <cmath>
#include <cstdio>
#include <limits>

#include "sdk/json/builder.h"
#include "server/base/base.h"

using namespace nibbler;

namespace {

int g_failed = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok    " : "FAILED", what);
    if (!ok) ++g_failed;
}

void builder() {
    json::Document d;
    check(d.parse("{\"k\": [1, \"\xC3\xBC\", null]}"), "a document");
    std::string s = "data: ";
    json::Builder j(s);
    j.begin_object().member("a", "x\"\n").member("b", 1).member("c", -0.5).member("d", true).member("e", nullptr);
    j.key("f").begin_array().integer(-3).unsigned_integer(~0ull).number(std::numeric_limits<double>::infinity());
    j.begin_object().end_object().begin_array().end_array().end_array();
    j.key("g").value(d.root()).key("h").raw("[2]").member("i", std::string_view("")).end_object();
    check(s == "data: {\"a\":\"x\\\"\\n\",\"b\":1,\"c\":-0.5,\"d\":true,\"e\":null,\"f\":[-3,18446744073709551615,null,{},[]],"
               "\"g\":{\"k\":[1,\"\xC3\xBC\",null]},\"h\":[2],\"i\":\"\"}",
          "every kind of value, with its commas");
    check(d.parse(std::string_view(s).substr(6)), "the text can be read again");
}

void helpers() {
    const double t = unix_now(), m = mono_ms();
    check(t > 1.7e9 && t < 1e11, "the time");
    check(mono_ms() >= m, "the clock does not go back");
    const std::string a = random_hex(12), b = random_hex(33);
    check(a.size() == 12 && b.size() == 33 && b.find_first_not_of("0123456789abcdef") == b.npos && a != b.substr(0, 12),
          "random digits");
    check(round_to(1.23456, 2) == 1.23 && round_to(-1.5, 0) == -2.0, "rounding");
    std::string s = "a\xC3\xBC\xE2\x82\xAC z";
    std::string whole = s;
    check(!cut_chars(whole, 5) && whole == s, "short text stays");
    check(cut_chars(s, 2) && s == "a\xC3\xBC", "text is cut between characters");
}

}  // namespace

int main() {
    builder();
    helpers();
    std::printf(g_failed ? "%d checks FAILED\n" : "all checks passed\n", g_failed);
    return g_failed ? 1 : 0;
}
