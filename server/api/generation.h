// generation.h - one request from the moment it is known to be right until its last byte: waiting for the model, the
// engine's work on it, and the answer in the client's API.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>

#include "sdk/api/kernel.h"
#include "server/api/fields.h"
#include "server/api/problem.h"
#include "server/api/service.h"
#include "server/api/thinking.h"
#include "server/dialects/writer.h"

namespace nibbler::api {

// A checked request. What it points to lives until answer() returns.
struct Job {
    dialects::Api api = dialects::Api::chat;
    std::string_view path, asked;             // the route, and the model as the client named it
    models::Table::Model* model = nullptr;
    const Front* front = nullptr;             // of this model
    const Fields* fields = nullptr;
    std::unique_ptr<Prompt> prompt;
    bool media = false;                       // the prompt has pictures or videos
    bool tools = false;                       // the model is offered some
    bool one_call = false;                    // the answer ends with its first complete call
    bool watched = false;                     // Request::watched
    int32_t max_tokens = 0;
    ThinkPlan think;                          // for a prompt that ends inside the thinking
    std::shared_ptr<const Grammar> grammar;   // null: none
    GrammarStart grammar_start = GrammarStart::reply;
    int32_t grammar_trigger = -1;
    int64_t prediction_tokens = 0;
    std::vector<int32_t> prediction;   // of a prompt that is no chat, for the engine
    std::optional<bool> load;                 // whether the model may be loaded for it; unset: as the settings say
    std::unique_ptr<dialects::Writer> writer;
};

// Counts a request as being prepared until done() or the end of the object.
class Preparing {
public:
    explicit Preparing(Counts& c) : counts_(&c) { ++counts_->preparing; }
    ~Preparing() { done(); }
    Preparing(const Preparing&) = delete;
    Preparing& operator=(const Preparing&) = delete;
    void done() {
        if (counts_) --counts_->preparing;
        counts_ = nullptr;
    }

private:
    Counts* counts_;
};

// Runs the request and sends the whole answer, a stream or one body. If no engine takes it, nothing has been sent and
// the reason is returned, except in a stream that has begun while the model was loading: that one is told.
Checked<void> answer(Service&, Job, watch::MonitorRecord&, Preparing&, http::Response&);

}  // namespace nibbler::api
