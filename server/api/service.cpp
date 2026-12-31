// service.cpp - what the routes share (service.h).
#include "server/api/service.h"

#include "server/base/base.h"

namespace nibbler::api {

Service::Service(const Settings& s, models::Table& t, Host& h)
    : settings(s), models(t), host(h), since(unix_now()), metrics(since),
      media({.fetch = s.image_fetch, .fetch_private = s.image_fetch_private,
             .log = [&h](std::string_view line) { h.log(Host::Level::warning, line); }}) {}

Result<std::shared_ptr<const grammar::Language>> Service::language(const models::Table::Model& m, const Front& front) {
    std::lock_guard lock(mu_);
    auto& v = languages_[&m];
    if (!v) {
        auto made = grammar::Language::make(front);
        if (!made) return std::unexpected(made.error());
        v = std::move(*made);
    }
    return v;
}

void Service::started(const models::Table::Model& m, uint64_t request, Running r) {
    std::lock_guard lock(mu_);
    running_[{&m, request}] = std::move(r);
}

void Service::ended(const models::Table::Model& m, uint64_t request) {
    std::lock_guard lock(mu_);
    running_.erase({&m, request});
}

std::optional<Running> Service::running(const models::Table::Model& m, uint64_t request) const {
    std::lock_guard lock(mu_);
    const auto it = running_.find({&m, request});
    return it == running_.end() ? std::nullopt : std::optional(it->second);
}

models::Table::Model* choose_model(const Service& s, std::string_view name) {
    if (!name.empty()) {
        if (auto* m = s.models.find(name)) return m;
        if (s.settings.unknown_model_fails) return nullptr;
    }
    return &s.models.default_model();
}

models::Table::Model* asked_model(const Service& s, const http::Request& in) {
    const std::string_view raw = in.query_value("model");
    if (!raw.empty()) {
        std::string name(raw);
        name.resize(http::percent_decode(name.data(), name.size(), true));
        return s.models.find(name);
    }
    auto* loaded = s.models.loaded();
    return loaded ? loaded : &s.models.default_model();
}

}  // namespace nibbler::api
