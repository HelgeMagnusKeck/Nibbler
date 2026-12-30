// tree.h - building JSON trees by hand: a json::Value owns nothing, so what it points to goes into a JsonStore. For the
// files of server/media.
#pragma once

#include <algorithm>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sdk/json/json.h"
#include "server/base/base.h"

namespace nibbler::media {

inline std::string_view keep(JsonStore& store, std::string text) {
    store.strings.push_back(std::make_unique<std::string>(std::move(text)));
    return *store.strings.back();
}

inline json::Value array_of(JsonStore& store, std::span<const json::Value> items) {
    json::Value* to = store.arrays.emplace_back(std::make_unique<json::Value[]>(items.size())).get();
    std::copy(items.begin(), items.end(), to);
    return json::Value::array({to, items.size()});
}

inline json::Value object_of(JsonStore& store, std::span<const json::Member> members) {
    json::Member* to = store.objects.emplace_back(std::make_unique<json::Member[]>(members.size())).get();
    std::copy(members.begin(), members.end(), to);
    return json::Value::object({to, members.size()});
}

// {"type": type, type: {"url": url}}: a picture or video part. `type` and `url` must live as long as the store.
inline json::Value url_part(JsonStore& store, std::string_view type, std::string_view url) {
    const json::Member inner[] = {{"url", json::Value::string(url)}};
    const json::Member part[] = {{"type", json::Value::string(type)}, {type, object_of(store, inner)}};
    return object_of(store, part);
}

// `object` with `key` set to `value`, in its place or at the end.
inline json::Value with_member(JsonStore& store, const json::Value& object, std::string_view key, const json::Value& value) {
    std::vector<json::Member> members(object.members().begin(), object.members().end());
    const auto at = std::find_if(members.begin(), members.end(), [&](const json::Member& m) { return m.key == key; });
    if (at != members.end()) at->value = value;
    else members.push_back({key, value});
    return object_of(store, members);
}

}  // namespace nibbler::media
