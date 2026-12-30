// render.cpp - from a chat request to the model's prompt (render.h).
#include "server/api/render.h"

#include <algorithm>
#include <vector>

#include "server/base/base.h"

namespace nibbler::api {

namespace {

// The request with its tools in the order the server remembers (tool_order.h). `store` holds what the result points
// to. True if anything moved.
bool arrange_tools(ToolOrder& order, const json::Value& request, json::Value& out, JsonStore& store) {
    const json::Value& tools = request["tools"];
    if (tools.size() < 2) return false;
    std::vector<std::string_view> names;
    names.reserve(tools.size());
    for (const json::Value& t : tools.items()) {
        const json::Value& f = t["function"].is_object() ? t["function"] : t;
        if (f["name"].as_string().empty()) return false;   // the kernel refuses it
        names.push_back(f["name"].as_string());
    }
    const std::vector<size_t> places = order.arrange(names);
    if (std::ranges::is_sorted(places)) return false;
    auto& items = store.arrays.emplace_back(std::make_unique<json::Value[]>(places.size()));
    for (size_t i = 0; i < places.size(); ++i) items[i] = tools[places[i]];
    const auto members = request.members();
    auto& copy = store.objects.emplace_back(std::make_unique<json::Member[]>(members.size()));
    std::ranges::copy(members, copy.get());
    for (json::Member& m : std::span(copy.get(), members.size()))
        if (m.key == "tools") m.value = json::Value::array(std::span(items.get(), places.size()));
    out = json::Value::object(std::span(copy.get(), members.size()));
    return true;
}

}  // namespace

Checked<Rendered> render(Service& s, const Front& front, const Need& need, const json::Value& request, std::string_view text,
                         RenderOptions options) {
    if (!need.abilities.tools && request["tools"].size() > 0) return std::unexpected(Problem("tools: this model cannot call tools", "tools"));
    JsonStore store;
    json::Value arranged = request;
    const bool moved = arrange_tools(s.tool_order, request, arranged, store);
    auto attached = s.media.attach(arranged, need.abilities.pictures, need.abilities.videos);
    if (!attached) return std::unexpected(Problem(attached.error()));
    Rendered r{std::move(*attached), nullptr};
    std::string changed;
    if (r.attached.changed || moved) text = changed = r.attached.text();
    options.media = r.attached.media;
    auto prompt = front.chat(text, options);
    if (!prompt) {
        Problem p(prompt.error());
        if (p.message.starts_with("tool_choice")) p.param = "tool_choice";
        return std::unexpected(std::move(p));
    }
    r.prompt = std::move(*prompt);
    return r;
}

}  // namespace nibbler::api
