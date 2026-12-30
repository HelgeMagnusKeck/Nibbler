// convert.h - internal to the two halves of the border (border.cpp in a kernel, server/models/kernel_file.cpp in the
// server): reading structs that may come from an older or newer maker, and the small types both halves translate.
#pragma once

#include <algorithm>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include "sdk/api/kernel.h"

namespace nibbler::detail {

// A copy of *from: what its maker knew, zeros for the rest. Null gives all zeros.
template <class T>
T take(const T* from) {
    static_assert(std::is_trivially_copyable_v<T>);
    T to{};
    if (from) std::memcpy(&to, from, std::min<size_t>(from->size, sizeof(T)));
    to.size = sizeof(T);
    return to;
}

// Writes `value` to a struct the other side made, as far as that side knows its fields.
template <class T>
void give(T* to, T value) {
    const uint32_t size = to->size;
    std::memcpy(to, &value, std::min<size_t>(size, sizeof(T)));
    to->size = size;
}

// The element after `at` in an array of structs.
template <class T>
const T* next(const T* at) {
    return reinterpret_cast<const T*>(reinterpret_cast<const char*>(at) + at->size);
}

// Texts and token ids. The C++ side of an empty NibStr is an empty view, never a null one with a length.
inline NibStr str(std::string_view s) { return {s.data(), s.size()}; }
inline std::string_view view(NibStr s) { return s.data ? std::string_view(s.data, s.size) : std::string_view(); }
inline NibIds ids(std::span<const int32_t> s) { return {s.data(), s.size()}; }
inline std::span<const int32_t> view(NibIds s) { return {s.data, s.data ? s.size : 0}; }

inline void put(NibOut out, std::string_view s) {
    if (out.put) out.put(out.to, s.data(), s.size());
}
inline void put(NibError to, const Error& e) {
    if (to.set) to.set(to.to, static_cast<int32_t>(e.fault), str(e.message));
}
// A NibError that writes to an Error.
inline NibError into(Error& e) {
    return {&e, [](void* to, int32_t fault, NibStr sentence) {
                *static_cast<Error*>(to) = {std::string(view(sentence)), static_cast<Fault>(fault)};
            }};
}
// A NibOut that appends to a string, and one for ids.
inline NibOut into(std::string& s) {
    return {&s, [](void* to, const char* data, size_t size) { static_cast<std::string*>(to)->append(data, size); }};
}
inline NibIdsOut into(std::vector<int32_t>& v) {
    return {&v, [](void* to, const int32_t* p, size_t n) {
                auto& out = *static_cast<std::vector<int32_t>*>(to);
                out.insert(out.end(), p, p + n);
            }};
}

// border(x) is the C form of a C++ value and points into it; the function named after the value makes the C++ form.
inline NibSampling border(const Sampling& s) {
    return {sizeof(NibSampling), s.temperature, s.top_p, s.min_p, s.top_k, s.presence, s.frequency, s.repetition, s.last_n,
            s.seed};
}
inline Sampling sampling(const NibSampling* from) {
    const NibSampling s = take(from);
    return {s.temperature, s.top_p, s.min_p, s.top_k, s.presence, s.frequency, s.repetition, s.last_n, s.seed};
}

// What is free.
inline NibMemory border(const Memory& m) {
    return {sizeof(NibMemory), m.one, m.most, m.gpu, m.ram, m.mapped, m.commit};
}
inline Memory memory(const NibMemory& m) { return {m.most, m.gpu, m.ram, m.one != 0, m.mapped, m.commit}; }

// What is held.
inline NibHeld border(const HeldMemory& m, bool process = false) { return {sizeof(NibHeld), process, m.gpu, m.mapped, m.ram}; }
inline HeldMemory held(const NibHeld& m) { return {m.gpu, m.mapped, m.ram}; }

// Abilities are bits in the C form.
inline uint32_t border(const Abilities& a) {
    return (a.ends_thinking ? NIB_ENDS_THINKING : 0) | (a.grammar ? NIB_GRAMMAR : 0) | (a.logprobs ? NIB_LOGPROBS : 0) |
           (a.one_call ? NIB_ONE_CALL : 0) | (a.routes ? NIB_ROUTES : 0) | (a.trim ? NIB_TRIM : 0) |
           (a.pictures ? NIB_PICTURES : 0) | (a.videos ? NIB_VIDEOS : 0) | (a.tools ? NIB_TOOLS : 0) |
           (a.turns ? NIB_TURNS : 0);
}
inline Abilities abilities(uint32_t bits) {
    return {(bits & NIB_ENDS_THINKING) != 0, (bits & NIB_GRAMMAR) != 0, (bits & NIB_LOGPROBS) != 0,
            (bits & NIB_ONE_CALL) != 0, (bits & NIB_ROUTES) != 0, (bits & NIB_TRIM) != 0,
            (bits & NIB_PICTURES) != 0, (bits & NIB_VIDEOS) != 0, (bits & NIB_TOOLS) != 0,
            (bits & NIB_TURNS) != 0};
}

// How the model writes tool calls.
inline NibCalls border(const CallFormat& c) {
    return {sizeof(NibCalls), c.open, c.close, c.arguments == CallFormat::Arguments::blocks, str(c.before_name),
            str(c.after_name), str(c.before_key), str(c.after_key), str(c.after_value), str(c.end), ids(c.opening)};
}
inline CallFormat calls(const NibCalls* from) {
    if (!from) return {};
    const NibCalls c = take(from);
    return {c.open, c.close, view(c.before_name), view(c.after_name),
            c.blocks ? CallFormat::Arguments::blocks : CallFormat::Arguments::json, view(c.before_key), view(c.after_key),
            view(c.after_value), view(c.end), view(c.opening)};
}

}  // namespace nibbler::detail
