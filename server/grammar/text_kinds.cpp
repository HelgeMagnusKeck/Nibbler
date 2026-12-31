// text_kinds.cpp - reading a parameter's schema for its types (text_kinds.h).
#include "server/grammar/text_kinds.h"

#include <span>
#include <string_view>

namespace nibbler::grammar {

using json::Value;

namespace {

bool is_text_type(const Value& v) { return v.is_string() && v.as_string() == "string"; }
bool is_null_type(const Value& v) { return v.is_string() && v.as_string() == "null"; }

bool all_strings(const Value& list) {
    for (const Value& e : list.items())
        if (!e.is_string()) return false;
    return true;
}

}  // namespace

TextKinds text_kinds(const Value& schema) noexcept {
    if (!schema.is_object()) return {};
    const Value& enumeration = schema["enum"];
    if (enumeration.is_array() && enumeration.size() != 0) return {all_strings(enumeration), false};
    const Value& type = schema["type"];
    if (type.is_string()) return {type.as_string() == "string", type.as_string() == "null"};
    if (type.is_array()) {
        TextKinds k;
        for (const Value& t : type.items()) {
            k.text = k.text || is_text_type(t);
            k.null = k.null || is_null_type(t);
        }
        return k;
    }
    if (!type.is_null()) return {};   // a type that is neither a string nor a list
    for (std::string_view k : {"enum", "const", "properties", "items"})
        if (schema.find(k) != nullptr) return {};
    const Value* only = nullptr;
    int unions = 0;
    for (std::string_view k : {"anyOf", "oneOf", "allOf"}) {
        const Value& u = schema[k];
        if (u.is_array()) {
            ++unions;
            if (only == nullptr) only = &u;
        }
    }
    if (unions != 1 || only->size() == 0 || (schema["allOf"].is_array() && only->size() != 1)) return {};
    TextKinds k;
    for (const Value& branch : only->items()) {
        const Value& bt = branch["type"];
        // the branch's types: a list, or one value; a missing type is neither string nor null
        std::span<const Value> types = bt.items();
        if (!bt.is_array()) types = {&bt, 1};
        if (types.empty()) return {};
        for (const Value& t : types)
            if (!is_text_type(t) && !is_null_type(t)) return {};
        for (std::string_view key : {"enum", "const", "anyOf", "oneOf", "allOf", "properties", "items", "$ref"})
            if (branch.find(key) != nullptr) return {};
        for (const Value& t : types) {
            k.text = k.text || is_text_type(t);
            k.null = k.null || is_null_type(t);
        }
    }
    return k;
}

}  // namespace nibbler::grammar
