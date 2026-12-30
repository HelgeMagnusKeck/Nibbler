// generate.cpp - from the bytes of a generating request to a checked job (generate.h).
#include "server/api/generate.h"

#include <format>

#include "sdk/text/utf8.h"
#include "server/api/generation.h"
#include "server/api/render.h"
#include "server/api/tools.h"
#include "server/base/base.h"
#include "server/media/inline.h"

namespace nibbler::api {

namespace {

using dialects::Api;
using json::Value;

// Tokens between the longest reply and the end of the context: an engine that drafts writes ahead of what it delivers.
constexpr int64_t kSpare = 8;

std::string_view path_of(Api api) {
    switch (api) {
    case Api::completions: return "/v1/completions";
    case Api::messages: return "/v1/messages";
    case Api::responses: return "/v1/responses";
    case Api::chat: break;
    }
    return "/v1/chat/completions";
}

// The field that says what form the answer must have, as each API calls it.
std::string_view format_field(Api api, const Value& sent) {
    if (api == Api::responses) return "text.format";
    if (api == Api::messages) return sent["output_config"].find("format") ? "output_config.format" : "output_format";
    return "response_format";
}

// The prompt of a text completion: a text, or token ids (a list, or a list with one of either).
Checked<std::unique_ptr<Prompt>> raw_prompt(const Front& front, const Value& prompt) {
    const Value& p = prompt.is_array() && prompt.size() == 1 && !prompt[0].is_int64() ? prompt[0] : prompt;
    Result<std::unique_ptr<Prompt>> made;
    if (p.is_string() && !p.as_string().empty()) {
        made = front.prompt(p.as_string(), true);
    } else if (p.is_array() && p.size() > 0 && p[0].is_int64()) {
        std::vector<int32_t> ids;
        ids.reserve(p.size());
        const int32_t vocab = front.facts().vocab;
        for (const Value& v : p.items()) {
            if (!v.is_int64() || v.as_int64() < 0 || v.as_int64() >= vocab)
                return std::unexpected(Problem(std::format("prompt: token ids go from 0 to {}", vocab - 1), "prompt"));
            ids.push_back(static_cast<int32_t>(v.as_int64()));
        }
        made = front.prompt(std::span<const int32_t>(ids));
    } else {
        return std::unexpected(Problem("prompt: send one text that is not empty, or one list of token ids", "prompt"));
    }
    if (!made) return std::unexpected(Problem(made.error()));
    return std::move(*made);
}

// How many tokens the reply may have. A request is never shortened: what does not fit is refused.
Checked<int32_t> fit(int64_t prompt, int64_t wanted, int64_t context) {
    const int64_t room = context - prompt - kSpare;
    if (room >= 1 && wanted <= room) return static_cast<int32_t>(wanted < 0 ? room : wanted);
    return std::unexpected(Problem(
        room < 1 ? std::format("the prompt has {} tokens and leaves no room to answer: the context holds {}. Requests are never "
                               "shortened: send a shorter conversation", prompt, context)
                 : std::format("the prompt has {} tokens, and {} more for the answer exceed the context of {}. Requests are never "
                               "shortened: send max_tokens of at most {}, or a shorter conversation", prompt, wanted, context, room),
        {}, "context_length_exceeded"));
}

std::optional<bool> autoload(const http::Request& in) {
    const std::string_view v = in.query_value("autoload");
    if (v == "true" || v == "1") return true;
    if (v == "false" || v == "0") return false;
    return std::nullopt;
}

// One request on its way to the engine. The members are in the order in which they depend on each other.
class Intake {
public:
    Intake(Service& s, http::Request& in, http::Response& out, Api api)
        : s_(s), in_(in), out_(out), api_(api), preparing_(s.counts), record_(s.monitor.open(path_of(api), unix_now())) {}
    ~Intake() {
        // Whatever went wrong, no record stays "running".
        std::lock_guard lock(record_->mu);
        if (record_->finished_at >= 0) return;
        record_->finished_at = unix_now();
        record_->state = "error";
        record_->http_status = 500;
        record_->error = "an internal error";
    }
    Intake(const Intake&) = delete;
    Intake& operator=(const Intake&) = delete;

    void run() {
        auto job = check();
        if (!job) return refuse(job.error());
        if (const auto r = answer(s_, std::move(*job), *record_, preparing_, out_); !r) refuse(r.error());
    }

private:
    void refuse(const Problem& p) {
        preparing_.done();   // before the client can know of it
        const bool gone = out_.cancelled();
        const std::string body = problem_body(p, api_);
        send_json(out_, p.status, body);   // does nothing in a stream that has begun: that one has been told
        std::lock_guard lock(record_->mu);
        record_->finished_at = unix_now();
        record_->state = gone ? "cancelled" : "error";
        record_->http_status = p.status;
        record_->error = p.message;
        record_->response.add(body, watch::kMonitorChars);
    }

    Checked<Job> check() {
        if (auto r = read(); !r) return std::unexpected(r.error());
        if (auto r = find_model(); !r) return std::unexpected(r.error());
        if (auto r = translate(); !r) return std::unexpected(r.error());
        const Facts& facts = front_->facts();
        auto fields = read_fields(request_, api_, facts.sampling);
        if (!fields) return std::unexpected(fields.error());
        fields_ = std::move(*fields);
        if (fields_.logprobs && !need_.abilities.logprobs)
            return std::unexpected(Problem("logprobs: this model does not report probabilities", "logprobs"));
        if (!fields_.seeded) fields_.sampling.seed = random_u64();
        {
            std::lock_guard lock(record_->mu);
            record_->seed = fields_.sampling.seed;
            record_->has_seed = true;
        }

        Job job;
        job.api = api_;
        job.path = path_of(api_), job.asked = asked_;
        job.model = model_, job.front = front_.get(), job.fields = &fields_;
        job.load = autoload(in_);
        if (auto r = make_prompt(job); !r) return std::unexpected(r.error());

        const auto length = static_cast<int64_t>(job.prompt->ids.size());
        const auto room = fit(length, fields_.max_tokens, need_.context > 0 ? need_.context : facts.max_context);
        if (!room) return std::unexpected(room.error());
        job.max_tokens = *room;
        if (auto r = make_grammar(job); !r) return std::unexpected(r.error());
        if (job.prompt->thinking || job.prompt->may_think)
            job.think = plan_thinking(facts, fields_, job.max_tokens, job.prompt->may_think, s_.settings.answer_room,
                                      s_.settings.thinking_loop);
        if (!fields_.prediction.empty()) {
            front_->encode(fields_.prediction, false, job.prediction);
            job.prediction_tokens = static_cast<int64_t>(job.prediction.size());
            if (api_ != Api::completions) job.prediction.clear();   // a chat's is read with the chat
        }
        // A stream without tools is a chat somebody reads as it comes. An agent, or a client that takes the answer in
        // one piece, can wait a little for the others.
        job.watched = fields_.priority == Fields::Priority::watched ||
                      (fields_.priority == Fields::Priority::automatic && fields_.stream && request_["tools"].size() == 0);
        job.writer = dialects::make_writer(api_, {.model = id_, .prompt_tokens = length, .stream = fields_.stream,
                                                  .include_usage = fields_.include_usage, .return_progress = fields_.return_progress,
                                                  .timings_per_token = fields_.timings_per_token, .logprobs = fields_.logprobs,
                                                  .request = &sent_, .responses = &responses_});
        std::lock_guard lock(record_->mu);
        record_->prompt_tokens = static_cast<int32_t>(length);
        return job;
    }

    Checked<void> read() {
        auto body = read_body(in_, doc_);
        if (!body) {
            std::string text;
            text::utf8_sanitize(std::string_view(in_.body.data(), std::min<size_t>(in_.body.size(), 4 * watch::kMonitorChars)), text);
            std::lock_guard lock(record_->mu);
            record_->input.add(text, watch::kMonitorChars);
            return std::unexpected(body.error());
        }
        sent_ = *body;
        JsonStore store;
        const std::string input = watch::request_text(media::elide_media(sent_, store));
        std::lock_guard lock(record_->mu);
        record_->input.add(input, watch::kMonitorChars);
        record_->stream = truthy(sent_["stream"]);
        if (const Value* f = sent_.find("response_format")) {
            record_->response_format.clear();
            json::dump(*f, record_->response_format, {.ensure_ascii = false});
        }
        return {};
    }

    Checked<void> find_model() {
        const Value* name = sent_.find("model");
        if (name && !name->is_null()) {
            asked_ = name->as_string();
            if (name->is_string()) model_ = choose_model(s_, asked_);
            if (!model_)
                return std::unexpected(Problem(404, api_ == Api::messages ? "not_found_error" : "invalid_request_error",
                                               std::format("there is no model {}: GET /v1/models lists them", shown(*name)),
                                               "model", "model_not_found"));
        } else {
            model_ = &s_.models.default_model();
        }
        auto front = s_.models.front(*model_);
        if (!front) return std::unexpected(Problem(front.error()));
        front_ = std::move(*front);
        models::ModelStatus status = s_.models.status(*model_);
        need_ = std::move(status.need);
        id_ = std::move(status.id);
        if (asked_.empty()) asked_ = id_;
        std::lock_guard lock(record_->mu);
        record_->asked = asked_;
        record_->model = id_;
        return {};
    }

    // Messages and Responses become chat requests.
    Checked<void> translate() {
        request_ = sent_;
        text_ = std::string_view(in_.body.data(), in_.body.size());
        if (api_ == Api::chat || api_ == Api::completions) return {};
        auto chat = api_ == Api::messages ? dialects::messages_to_chat(sent_) : dialects::responses_to_chat(sent_, responses_);
        if (!chat) return std::unexpected(Problem(chat.error().message, chat.error().param, chat.error().code));
        translated_text_ = std::move(*chat);
        json::ParseOptions room;
        room.max_nodes = dialects::kTranslatedNodes;
        if (!translated_.parse(translated_text_, room))
            return std::unexpected(Problem(500, "server_error", "the request could not be translated"));
        request_ = translated_.root();
        text_ = translated_text_;
        return {};
    }

    Checked<void> make_prompt(Job& job) {
        const auto field = format_field(api_, sent_);
        // Anthropic promises the schema, so there it is strict without being said.
        auto format = grammar::read_answer_format(request_, field, api_ == Api::messages);
        if (!format) return std::unexpected(Problem(format.error().message, std::string(field)));
        format_ = std::move(*format);
        if (api_ == Api::completions) {
            auto p = raw_prompt(*front_, request_["prompt"]);
            if (!p) return std::unexpected(p.error());
            job.prompt = std::move(*p);
            return plan_grammar(false);
        }
        if (request_["messages"].size() == 0)
            return std::unexpected(api_ == Api::responses ? Problem("input: send at least one item", "input")
                                                          : Problem("messages: send a list with at least one message", "messages"));
        auto tools = read_tools(request_, api_, responses_);
        if (!tools) return std::unexpected(Problem(tools.error().message, std::string(error_field(tools.error().message))));
        tools_ = std::move(*tools);
        for (const Tool& t : tools_.tools) grammar_tools_.push_back({t.name, t.parameters, t.strict, t.schema_field});
        if (auto r = plan_grammar(false); !r) return std::unexpected(r.error());
        auto r = render(s_, *front_, need_, request_, text_, {.grammar_writes_calls = plan_.shape == grammar::Shape::calls});
        if (!r) return std::unexpected(r.error());
        rendered_ = std::move(r->attached);
        job.prompt = std::move(r->prompt);
        job.media = !rendered_.media.empty();
        // Only now it is known whether the answer comes after a thinking.
        if (job.prompt->thinking || job.prompt->may_think)
            if (auto again = plan_grammar(true); !again) return std::unexpected(again.error());
        job.tools = !tools_.tools.empty();
        job.one_call = job.tools && tools_.one_call();
        std::string shown_tools = watch::tools_text(request_["tools"]);
        std::lock_guard lock(record_->mu);
        record_->tools = std::move(shown_tools);
        return {};
    }

    // What a grammar must hold the reply to, if anything.
    Checked<void> plan_grammar(bool thinking) {
        bool needed = format_.json();
        std::string field = format_.json() ? format_.param : "";
        for (const grammar::Tool& t : grammar_tools_)
            if (t.strict && !std::exchange(needed, true)) field = t.param;
        if (!needed) return {};
        if (!need_.abilities.grammar)
            return std::unexpected(Problem(field + ": this model cannot hold its reply to a schema", field));
        auto language = s_.language(*model_, *front_);
        if (!language) return std::unexpected(Problem(language.error()));
        language_ = std::move(*language);
        auto p = grammar::make_plan(format_, grammar_tools_, tools_.choice, tools_.forced, tools_.parallel, thinking,
                                    language_->calls, field);
        if (!p) return std::unexpected(Problem(p.error().message, field));
        plan_ = std::move(*p);
        return {};
    }

    Checked<void> make_grammar(Job& job) {
        if (plan_.shape == grammar::Shape::none) return {};
        std::string field;
        grammar::Report did;
        auto g = s_.grammars.get(plan_, format_, grammar_tools_, *language_, field, &did);
        if (!g) return std::unexpected(Problem(g.error().message, field));
        if (!did.hit)
            s_.host.log(Host::Level::info, std::format("grammar ({}): {} bytes written in {:.1f} ms, compiled in {:.1f} ms",
                                                       grammar::shape_name(plan_.shape), did.text_bytes, did.text_ms, did.compile_ms));
        job.grammar = std::move(*g);
        job.grammar_start = plan_.start;
        job.grammar_trigger = plan_.trigger;
        return {};
    }

    Service& s_;
    http::Request& in_;
    http::Response& out_;
    const Api api_;
    Preparing preparing_;
    const std::shared_ptr<watch::MonitorRecord> record_;

    json::Document doc_, translated_;
    Value sent_, request_;                 // as the client sent it; as a chat request
    std::string translated_text_;
    std::string_view text_;                // of request_
    dialects::ResponsesInfo responses_;
    std::string_view asked_;               // the model's name as sent
    std::string id_;                       // and as served
    models::Table::Model* model_ = nullptr;
    std::shared_ptr<const Front> front_;
    Need need_;
    Fields fields_;
    grammar::AnswerFormat format_;
    ToolSet tools_;
    std::vector<grammar::Tool> grammar_tools_;
    std::shared_ptr<const grammar::Language> language_;   // null without a grammar
    grammar::Plan plan_;
    media::Attached rendered_;             // the pictures of the prompt
};

}  // namespace

void generate(Service& s, http::Request& in, http::Response& out, Api api) { Intake(s, in, out, api).run(); }

}  // namespace nibbler::api
