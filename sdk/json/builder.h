// builder.h - JSON text into a growing string, for answers whose size nobody knows in advance. writer.h is the one for
// the hot path: it writes into a buffer of fixed size.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "sdk/json/json.h"
#include "sdk/json/writer.h"

namespace nibbler::json {

// Appends the inside of a JSON string for `text` (no quotes). The text must be valid UTF-8.
void append_escaped(std::string& out, std::string_view text);

// Appends compact JSON to a string and places the commas. The caller keeps begin and end balanced and writes a key
// before each value inside an object.
//
//     Builder(out).begin_object().member("id", id).member("n", 3).end_object();
class Builder {
public:
    explicit Builder(std::string& out) : out_(out) {}

    Builder& begin_object() { return open('{'); }
    Builder& end_object() { return close('}'); }
    Builder& begin_array() { return open('['); }
    Builder& end_array() { return close(']'); }
    Builder& key(std::string_view name) {
        string(name);
        out_ += ':';
        comma_ = false;
        return *this;
    }

    Builder& string(std::string_view text) {
        before();
        out_ += '"';
        append_escaped(out_, text);
        out_ += '"';
        return *this;
    }
    Builder& integer(int64_t value);
    Builder& unsigned_integer(uint64_t value);
    // Infinities and NaN, for which JSON has no text, become null.
    Builder& number(double value);
    Builder& boolean(bool value) { return raw(value ? "true" : "false"); }
    Builder& null() { return raw("null"); }
    // A value that already is JSON text.
    Builder& raw(std::string_view json) {
        before();
        out_ += json;
        return *this;
    }
    // A value of a parsed document; null if it cannot be printed.
    Builder& value(const Value& v);

    // "name": value
    Builder& member(std::string_view name, std::string_view text) { return key(name).string(text); }
    Builder& member(std::string_view name, const char* text) { return key(name).string(text); }
    Builder& member(std::string_view name, bool v) { return key(name).boolean(v); }
    Builder& member(std::string_view name, double v) { return key(name).number(v); }
    Builder& member(std::string_view name, int32_t v) { return key(name).integer(v); }
    Builder& member(std::string_view name, int64_t v) { return key(name).integer(v); }
    Builder& member(std::string_view name, uint32_t v) { return key(name).unsigned_integer(v); }
    Builder& member(std::string_view name, uint64_t v) { return key(name).unsigned_integer(v); }
    Builder& member(std::string_view name, std::nullptr_t) { return key(name).null(); }

private:
    void before() {
        if (comma_) out_ += ',';
        comma_ = true;
    }
    Builder& open(char bracket) {
        before();
        out_ += bracket;
        comma_ = false;
        return *this;
    }
    Builder& close(char bracket) {
        out_ += bracket;
        comma_ = true;
        return *this;
    }

    std::string& out_;
    bool comma_ = false;   // a comma is due before the next value or key
};

}  // namespace nibbler::json
