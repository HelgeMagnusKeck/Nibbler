// service.h - what the routes share: the models, the settings that are about requests, and what the server remembers.
// One object for the server's life.
#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "server/api/tool_order.h"
#include "server/grammar/structured.h"
#include "server/http/http.h"
#include "server/media/media.h"
#include "server/models/table.h"
#include "server/settings.h"
#include "server/watch/monitor.h"

namespace nibbler::api {

// A request an engine is working on, for the slots view.
struct Running {
    double started = 0;             // seconds since 1970
    std::string path, asked;        // the route, and the model as the client named it
    int32_t max_tokens = 0;
    std::string_view api;           // openai, anthropic, responses
};

// How many requests are where. A request moves from `preparing` to `taken` to `ended`; read in the order preparing,
// ended, taken, none is ever missed.
struct Counts {
    std::atomic<int64_t> preparing = 0;   // checked, waiting for their model, their pictures read
    std::atomic<int64_t> taken = 0;       // an engine took them, since the start
    std::atomic<int64_t> ended = 0;       // of these, the ones that are over
};

struct Service {
    Service(const Settings& s, models::Table& t, Host& h);

    const Settings& settings;
    models::Table& models;
    Host& host;
    const double since;             // the server's start, seconds since 1970

    watch::Monitor monitor;
    watch::Metrics metrics;
    ToolOrder tool_order;
    media::Library media;
    grammar::Cache grammars;
    Counts counts;
    // The server ends: no request waits any longer, and running replies end with an error that says so.
    std::atomic<bool> stopping = false;

    // What the grammars need to know of a model; made at the first use, which takes some 50 ms.
    Result<std::shared_ptr<const grammar::Language>> language(const models::Table::Model&, const Front&);

    // Requests by their model and the engine's number for them.
    void started(const models::Table::Model&, uint64_t request, Running);
    void ended(const models::Table::Model&, uint64_t request);
    std::optional<Running> running(const models::Table::Model&, uint64_t request) const;

private:
    using Key = std::pair<const models::Table::Model*, uint64_t>;
    mutable std::mutex mu_;
    std::map<Key, Running> running_;
    std::map<const models::Table::Model*, std::shared_ptr<const grammar::Language>> languages_;
};

// The model a request means. `name`: what it says, empty for nothing. A name nobody knows is the default model, or null
// when the settings make it an error.
models::Table::Model* choose_model(const Service&, std::string_view name);
// The model a status route is about: the one `?model=` names (null if there is none), else the loaded one, else the
// default.
models::Table::Model* asked_model(const Service&, const http::Request&);

}  // namespace nibbler::api
