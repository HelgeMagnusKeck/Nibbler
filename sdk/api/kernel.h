// kernel.h - what a kernel is: a descriptor (Kernel), the model's text side (Front) and its GPU side (Engine). The
// server uses the same classes for its half; between the two files they travel as border.h. The contract, with threads,
// ownership and the life of an engine, is docs/kernel-interface.md.
//
// A kernel derives from Front, Prompt, Parser and Engine, fills in a Kernel and names it once:
//
//     static const nibbler::Kernel kernel = {.name = "mymodel", ...};
//     NIBBLER_KERNEL(kernel)
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sdk/api/border.h"
#include "sdk/api/result.h"

namespace nibbler {

// ---- options -------------------------------------------------------------------------------------------------------

// What an option's value is; a path is a text that names a file or folder, a choice one of the texts in Option::choices.
enum class OptionKind : int32_t { flag, integer, real, text, path, choice };

// One option of a kernel. The server reads the command line and the settings file with this table, prints it for
// --help, and refuses values that do not fit the kind.
struct Option {
    std::string_view name;            // on the command line, without the dashes: "context"
    std::string_view key;             // in the settings file: "context"
    std::string_view help;            // one line
    OptionKind kind = OptionKind::flag;
    std::string_view def;             // the default as text ("on", "8", ""); empty: the kernel decides, help says how
    std::string_view choices;         // choice: the values, separated by '|'
    bool changes_output = false;      // replies differ with it: it trades exactness for speed or memory
    std::string_view title = {};      // for forms: "Context length"; empty: programs make one from the name
    std::string_view section = {};    // the name of a flag: this option does nothing while that is off, and forms show both
                                      // in a section with that flag as its switch

    // Option{...}.titled("Context length")
    constexpr Option titled(std::string_view text) const {
        Option o = *this;
        o.title = text;
        return o;
    }
    // Option{...}.under("fast")
    constexpr Option under(std::string_view flag) const {
        Option o = *this;
        o.section = flag;
        return o;
    }
};

// The options of one start: what the user has set, over the defaults of the kernel's table. An option that is not in
// the table, or a value that does not fit, cannot get here.
class Options {
public:
    Options() = default;
    explicit Options(std::span<const Option> table) : table_(table) {}
    // Sets one option; a later call for the same name wins. Fails for an unknown name or a value that does not fit.
    Result<> set(std::string_view name, std::string_view value);

    bool is_set(std::string_view name) const;             // by the user
    std::string_view text(std::string_view name) const;   // the value or the default; empty for neither
    bool flag(std::string_view name) const;
    int64_t integer(std::string_view name) const;         // 0 when there is neither value nor default
    double real(std::string_view name) const;             // the same

    std::span<const Option> table() const { return table_; }
    // What the user has set, in no particular order.
    struct Setting { std::string name, value; };
    std::span<const Setting> settings() const { return set_; }

private:
    std::span<const Option> table_;
    std::vector<Setting> set_;
};

// ---- the machine and the model -------------------------------------------------------------------------------------

// A GPU that has been started.
struct Device {
    std::string arch;                         // as its maker names it: "12.1" (compute capability), "gfx1151"
    std::string name;
    int32_t units = 0;                        // streaming multiprocessors, compute units
    bool shares_memory = false;               // the GPU and the processor use the same memory
    uint64_t memory = 0;                      // bytes, as the driver reports them
    std::string driver;                       // what it runs at most: "CUDA 13.5"
};

// What is free now, in bytes. The server compares it with a model's Need.
struct Memory {
    uint64_t most = 0;                        // GPU memory the driver would still give, slower memory it borrows
                                              // included; 0: unknown
    uint64_t gpu = 0;                         // of it, what the GPU reads at full speed
    uint64_t ram = 0;                         // the system's memory
    bool one = false;                         // gpu and ram are the same memory, `ram`
    uint64_t mapped = UINT64_MAX;             // of ram, what the GPU may still map
    uint64_t commit = UINT64_MAX;             // what gpu and ram may still take together: Windows' commit limit
};

// What loaded models hold of the computer's memory, in bytes.
struct HeldMemory {
    uint64_t gpu = 0;                         // of the GPU's
    uint64_t mapped = 0;                      // of the system's, mapped for the GPU
    uint64_t ram = 0;                         // of the system's besides
};

class Host;

// The GPUs of one maker, as a helper of the SDK (sdk/nvidia: gpu::kNvidia) or the kernel itself drives them. Kernel
// files share a process: each has its own copy of this, and all of them work on the one GPU.
struct Gpu {
    std::string_view maker;                   // lower case, as in model.json: "nvidia", "amd"
    // Starts the GPU, or finds it started by another kernel file. Called before every load, by the same thread.
    Result<Device> (*start)(Host* host) = nullptr;
    // After start(), any thread. Null: not known, and the server takes it that there is room.
    Result<Memory> (*memory)() = nullptr;
    // What is held now; `ram` stays 0, the server counts it. After start(), any thread. Null: not known.
    struct Held {
        HeldMemory memory;
        bool process = false;                 // by the whole process; else by this kernel file alone
    };
    Result<Held> (*held)() = nullptr;
    // Keeps the display on while an engine of this kernel file works: loads, has requests, closes. `on`: from now on.
    // Else it may turn off once `linger_s` seconds have passed without another call; with 0 at once, and nothing of this
    // function runs on when it returns. One call at a time, any thread; must not throw. Null: the display is left alone.
    void (*keep_display)(bool on, int32_t linger_s) = nullptr;
};

// What a kernel finds in a folder it can load.
struct Model {
    std::string_view id;                      // the model's name for /v1/models: a constant of the kernel
    int32_t max_context = 0;                  // tokens the model can take
};

struct Sampling {
    float temperature = 1.0f;                 // 0: always the most likely token
    float top_p = 1.0f, min_p = 0.0f;
    int32_t top_k = 0;                        // <= 0: every token
    float presence = 0.0f, frequency = 0.0f;  // OpenAI's penalties
    float repetition = 1.0f;                  // llama.cpp's; 1: off
    int32_t last_n = 64;                      // how many of the latest tokens the penalties look at
    uint64_t seed = 0;                        // the server always sets one
};

// How the model writes a tool call:
//
//     open  before_name NAME after_name  ARGUMENTS  end  close
//
// ARGUMENTS is one JSON object, or for every argument the block  before_key KEY after_key VALUE after_value, where a
// value that is a string stands as it is and any other as JSON. The texts may contain control tokens by name. With this
// the server writes the grammars that hold a reply to the tools' schemas.
struct CallFormat {
    enum class Arguments : int32_t { json, blocks };
    int32_t open = -1;                        // the token a call begins with; -1: the server cannot hold calls to schemas
    int32_t close = -1;                       // the token it ends with; -1: it is over after `end`
    std::string_view before_name, after_name;
    Arguments arguments = Arguments::json;
    std::string_view before_key, after_key, after_value;   // blocks
    std::string_view end;
    // What always follows `open`. When the model opens a call and goes on with another token than the first of these,
    // the server writes them itself, and the call can be read. Empty: it does not.
    std::span<const int32_t> opening;
};

// Fixed facts of a model. The spans and texts live as long as the front.
struct Facts {
    std::string_view model_id;
    int32_t vocab = 0;                        // ids are 0 .. vocab - 1
    int32_t max_context = 0;
    std::span<const int32_t> end_ids;         // each of them ends a reply
    int32_t think_open = -1, think_close = -1;    // the tokens around the thinking; -1: the model has none
    std::span<const int32_t> wrap_up;         // ends a thinking that has become too long; its last id is think_close
    std::span<const std::string_view> efforts;    // the reasoning efforts the model knows, weakest first
    Sampling sampling;                        // what a request gets that says nothing
    int32_t route_layers = 0, route_experts = 0, route_top_k = 0;   // the shape of a Route; 0: no routes
    CallFormat calls;
};

// ---- the front: text in, text out ----------------------------------------------------------------------------------

// What a Media is.
enum class MediaKind : int32_t { picture, video };

// A picture or a video of a chat request. The server has its bytes and knows how to decode them; the kernel decides
// which frames it looks at and at what size. Lives as long as the prompt that was made with it. Any thread.
class Media {
public:
    virtual ~Media() = default;
    MediaKind kind = MediaKind::picture;
    uint64_t content = 0;                     // a hash of the bytes: equal for equal files
    int32_t width = 0, height = 0;            // in pixels, upright
    int64_t frames = 1;                       // a video: how many it has,
    double fps = 0;                           // and how many a second
    // Decodes the frames with these numbers, ascending from 0 (a picture: just 0), and calls `frame` with each one in
    // turn: width * height * 3 bytes, R G B, row by row from the top. Takes as long as decoding takes.
    virtual Result<> read(std::span<const int64_t> numbers,
                          const std::function<void(std::span<const uint8_t>)>& frame) const = 0;
};

struct RenderOptions {
    bool open_reply = true;                   // end with what makes the model answer
    bool want_text = false;                   // keep the prompt as text too
    // A tool call the request demands is written by the server's grammar: the prompt does not open it.
    bool grammar_writes_calls = false;
    // The request's pictures and videos. Whatever the client sent, the request has them as the parts
    // {"type": "image_url", "image_url": {"url": "media:0"}} and {"type": "video_url", "video_url": {"url": "media:1"}},
    // the number being the place in this list. Empty for a model without the ability.
    std::span<const Media* const> media;
};

// One rendered prompt. A kernel derives from it and keeps in the derived class what its parser and its engine want to
// know about the request: the tools, the segments, texts the reply may copy from. The server sees only these fields.
class Prompt {
public:
    virtual ~Prompt() = default;
    std::span<const int32_t> ids;             // owned by the derived class, like everything here
    // Written right after the thinking: the opening of a forced tool call. Without Abilities::ends_thinking the engine
    // leaves it out and the server sends it in Request::more. With `may_think` the server also writes it in the place of
    // a reply's first token that is not Facts::think_open, unless that token is all of it.
    std::span<const int32_t> after_thinking;
    bool thinking = false;                    // the prompt ends inside the model's thinking
    bool may_think = false;                   // it does not, but the model may open a thinking itself, by writing
                                              // Facts::think_open: then Request::think_budget and think_loop count for that
    std::string_view effort;                  // the reasoning effort in use, one of Facts::efforts; empty: none
    std::string_view text;                    // with RenderOptions::want_text
};

enum class EventKind : int32_t {
    reasoning,    // text: a piece of the thinking
    content,      // text: a piece of the answer
    tool_start,   // a tool call opens; name: the function
    tool_args,    // text: the next piece of the call's arguments as JSON
    tool_end,     // the call is over; name: the function, text: all its arguments as JSON
};

// A piece of a reply.
struct Event {
    EventKind kind = EventKind::content;
    std::string_view text;                    // UTF-8, whole characters
    std::string_view name;
    std::string_view raw;                     // tool_end: the whole call as the model wrote it
    uint32_t call = 0;                        // tool_*: the call's index in the reply
    bool complete = true;                     // tool_end: false when the reply ended inside the call
};

// Reads one reply, token by token. Used by one thread at a time.
class Parser {
public:
    virtual ~Parser() = default;
    // One token of the reply. Appends its events; their texts stay valid until the next call. True: it ended the reply.
    virtual bool push(int32_t id, std::vector<Event>& events) = 0;
    // The reply ends without an end token (its limit, a cancel): appends what was held back and closes an open call.
    virtual void finish(std::vector<Event>& events) = 0;
    // Whether the next token belongs to the thinking.
    virtual bool thinking() const = 0;
};

// The tokenizer and the chat format of one model folder. No GPU. The server makes it when it learns of the folder and
// keeps it also while the model is not loaded. Every function may be called from any thread, from several at once.
class Front {
public:
    virtual ~Front() = default;
    virtual const Facts& facts() const = 0;
    // The prompt of a chat request. `request`: the JSON text of an OpenAI chat completion request, whatever API the
    // client used. An error is a sentence for the client (HTTP 400).
    virtual Result<std::unique_ptr<Prompt>> chat(std::string_view request, const RenderOptions&) const = 0;
    // A prompt that is this text and nothing else. `special`: control tokens written as text become those tokens.
    virtual Result<std::unique_ptr<Prompt>> prompt(std::string_view text, bool special) const = 0;
    // A prompt that is these tokens. The ids are copied.
    virtual Result<std::unique_ptr<Prompt>> prompt(std::span<const int32_t> ids) const = 0;
    // A reader for the reply to `prompt`, which must outlive it.
    virtual std::unique_ptr<Parser> parser(const Prompt& prompt) const = 0;
    // Appends the tokens of a text.
    virtual void encode(std::string_view text, bool special, std::vector<int32_t>& ids) const = 0;
    // The bytes a token stands for, for a control token its name; not always whole characters. Valid as long as the
    // front; empty for an id outside the vocabulary.
    virtual std::string_view token_bytes(int32_t id) const = 0;
    virtual bool special(int32_t id) const = 0;       // a control token
};

// ---- the engine ----------------------------------------------------------------------------------------------------

// What an engine can do itself. For what it cannot, the server has its own way or refuses the request with a sentence.
struct Abilities {
    bool ends_thinking = false;   // Request::think_budget and think_loop; else the server ends it with a second request
    bool grammar = false;         // Request::grammar
    bool logprobs = false;        // Request::top_logprobs
    bool one_call = false;        // Request::one_call; else the server cancels after the first call
    bool routes = false;          // Engine::routes
    bool trim = false;            // Engine::trim
    bool pictures = false;        // RenderOptions::media with pictures, and Engine::prepare
    bool videos = false;          // the same with videos
    bool tools = false;           // the front renders a request's tools, its parser reads the calls
    bool turns = false;           // it works on the GPU only in its turns (class Turns): other engines may be open
};

// What a start with given options needs, in bytes, and what it gives. From plan(): no CUDA, no weights read.
struct Need {
    uint64_t device_fixed = 0;    // GPU memory whatever happens: weights, work buffers, graphs
    uint64_t pool_min = 0;        // GPU memory for conversations: the least that works,
    uint64_t pool_want = 0;       // what the kernel would take by itself,
    uint64_t pool_per_token = 0;  // and what one more token of context takes
    uint64_t pinned = 0;          // system memory the GPU maps
    int32_t context = 0;          // tokens one conversation may have
    int32_t slots = 0;            // requests that can run at once
    double load_seconds = 0;      // an estimate; 0: unknown
    Abilities abilities;
    std::string detail;           // for the server's plan output, one JSON object: the need by part, and in `options` the
                                  // values this start has for the options without a default
};

// A grammar the server has compiled for one request: which tokens may come next.
class GrammarState {
public:
    virtual ~GrammarState() = default;
    // Advances by one token. False: `id` is not allowed here, and nothing has changed.
    virtual bool accept(int32_t id) = 0;
    // Takes back the last `count` accepted tokens (drafts the model did not choose).
    virtual void rollback(int32_t count) = 0;
    // The tokens allowed next. At most `list_cap`: writes them ascending to `list` and returns how many. More: writes
    // one bit per id to `bits` ((vocab + 31) / 32 words, bit id & 31 of word id >> 5) and returns -1.
    virtual int32_t fill(std::span<uint32_t> bits, std::vector<int32_t>& list, int32_t list_cap) = 0;
    // The grammar is complete and nothing may follow.
    virtual bool done() const = 0;
};
class Grammar {
public:
    virtual ~Grammar() = default;
    // A state for one request. Any thread; the state itself is used by one thread at a time.
    virtual std::unique_ptr<GrammarState> start() const = 0;
};
// When a request's grammar begins: with the reply; after the thinking and Prompt::after_thinking, or, when the prompt
// leaves the thinking to the model (Prompt::may_think) and it opens none, with the reply's first token; or right after
// each time the model writes the token `trigger`, until the state is done().
enum class GrammarStart : int32_t { reply, after_thinking, trigger };

// One request. Everything but `prompt` and `grammar` needs to live only during submit().
struct Request {
    const Prompt* prompt = nullptr;           // made by the front of the same model; lives until the request is done
    std::span<const int32_t> more;            // continue behind these tokens, which follow the prompt's
    int32_t max_tokens = 0;                   // > 0; the server has fitted it into the context
    Sampling sampling;
    std::span<const int32_t> stop_ids;        // end the reply too, like Facts::end_ids
    int32_t top_logprobs = -1;                // >= 0: a TokenInfo per token with this many alternatives
    int32_t think_budget = 0;                 // > 0: after this many tokens of thinking the engine writes Facts::wrap_up,
                                              // or only its last id where max_tokens leaves no room for the words
    int32_t think_loop = 0;                   // > 0: after this many equal tokens in a row only that id
    std::string_view cache_salt;              // cached text is shared only between requests with the same salt
    bool cache = true;                        // false: read everything, keep nothing
    bool one_call = false;                    // stop after the first complete tool call
    bool watched = true;                      // someone reads along: other requests' reads may not hold it up
    std::shared_ptr<const Grammar> grammar;   // null: none
    GrammarStart grammar_start = GrammarStart::reply;
    int32_t grammar_trigger = -1;
    std::span<const int32_t> prediction;      // the text the client expects as the reply, to draft from; only for a prompt
                                              // that is no chat request: of a chat, Front::chat() reads it
};

// A token's own probability, before temperature and penalties, and the best alternatives.
struct TokenInfo {
    float logprob = 0.0f;
    std::span<const NibAlternative> top;
};

// While a prompt is read.
struct Progress {
    int32_t total = 0;        // tokens of the prompt
    int32_t cached = 0;       // of these, taken from the conversation cache
    int32_t processed = 0;    // read so far, the cached ones counted in
    double ms = 0;            // since the read began
};

enum class FinishReason : int32_t {
    stop,         // an end token or a stop id; it was delivered as the last token
    length,       // max_tokens, or the context is full
    cancelled,
    failed,       // Finish::error says why
};

struct Finish {
    FinishReason reason = FinishReason::stop;
    int32_t slot = -1;            // where it ran; -1: it never did
    int32_t prompt_tokens = 0;
    int32_t cached_tokens = 0;    // of these, taken from the conversation cache
    int32_t written = 0;          // tokens delivered
    int32_t decoded = 0;          // tokens the model computed, for the speed; `written` unless the end was cut
    int32_t drafted = 0, drafts_kept = 0;
    int32_t prediction_kept = 0;  // of drafts_kept: copied from the request's `prediction`
    double prompt_ms = 0;         // reading what was not cached
    double write_ms = 0;          // from the end of the read to the last token
    std::string_view error;
};

// Where a request's tokens go. The engine calls it on its own thread, one call at a time, and a call must not block.
// The order is progress*, tokens*, done once; after done() has returned the engine does not touch the sink again.
class Sink {
public:
    virtual ~Sink() = default;
    virtual void progress(const Progress&) {}
    // The tokens of one round. `info`: one per token when the request asked for it, else empty.
    virtual void tokens(std::span<const int32_t> ids, std::span<const TokenInfo> info) = 0;
    virtual void done(const Finish&) = 0;
};

// What a slot does: nothing, reading a prompt, writing a reply.
enum class SlotState : int32_t { idle, reading, writing };

// A place in which a request runs.
struct Slot {
    SlotState state = SlotState::idle;
    uint64_t request = 0;                     // 0: idle
    int32_t prompt_tokens = 0;
    int32_t read = 0;                         // of the prompt, the cached part counted in
    int32_t cached = 0;
    int32_t written = 0, max_tokens = 0;
    int32_t context_used = 0;
    int64_t drafted = 0, drafts_kept = 0;
    double first_token_s = -1;                // from submit() to the first token; < 0 before it
    double prompt_ms = -1;                    // < 0 while the prompt is read
    float tokens_per_s = 0;                   // the writing speed now
    double read_ms = 0;                       // since the read began, while the prompt is read
    float tokens_per_round = 0;                   // tokens a round writes, the mean so far
};

// What an engine is doing. A copy the engine made after its last round.
struct Status {
    bool failed = false;                      // stopped for good: submit() refuses, and the engine must be closed
    uint64_t rounds = 0;
    int32_t context = 0;                      // tokens one conversation may have
    int32_t queued = 0;                       // requests waiting for a slot
    std::vector<Slot> slots;
    // the conversation cache since the start; zeros for an engine without one
    int32_t conversations = 0;
    int64_t lookups = 0, hits = 0, tokens_reused = 0, evictions = 0;
};

// One token's way through a mixture-of-experts model: the experts each layer chose for it.
struct Route {
    uint64_t seq = 0;                         // 1, 2, 3 ... over all requests
    uint64_t request = 0;
    int32_t slot = 0;
    int32_t token = 0;
    std::vector<uint16_t> experts;            // route_layers * route_top_k, layer by layer, the most probable first
};

// One loaded model. Made by Kernel::open, which returns when it can take requests; the destructor saves what is to be
// saved, stops its threads and frees all its memory. No request may be running then.
class Engine {
public:
    virtual ~Engine() = default;
    // Does what a prompt with pictures or videos needs before submit() can take it: decodes them and runs the model's
    // encoder. Waits until that is done. `cache` as in Request. Called once per prompt that was made with media; what
    // it made stays with the prompt. Any thread.
    virtual Result<> prepare(Prompt& prompt, bool cache) {
        (void)prompt, (void)cache;
        return {};
    }
    // Any thread. Queues a request; the number names it from then on: never 0, never used twice. An error is a sentence
    // for the client, and the sink is not called. The sink must live until its done() has returned.
    virtual Result<uint64_t> submit(const Request&, Sink*) = 0;
    // Any thread, any time. The request ends after the round that is running, with done(cancelled). An unknown number
    // is ignored.
    virtual void cancel(uint64_t request) = 0;
    // Any thread; does not wait for the GPU.
    virtual Status status() const = 0;
    // What this kernel has to say beyond Status, one JSON object. Any thread.
    virtual std::string extras() const { return "{}"; }
    // Gives back up to `bytes` of the conversations' memory and returns how much it was. Only while no request runs.
    virtual uint64_t trim(uint64_t bytes) { (void)bytes; return 0; }
    // Appends the records after `since` (0: only the newest), oldest first, at most `most`; returns the `since` for the
    // next call. An engine may record only while someone asks. Any thread.
    virtual uint64_t routes(uint64_t since, size_t most, std::vector<Route>& out) const {
        (void)most, (void)out;
        return since;
    }
};

// ---- the descriptor ------------------------------------------------------------------------------------------------

// What the server lends a kernel. Any thread.
class Host {
public:
    virtual ~Host() = default;
    enum class Level : int32_t { info, warning, error };
    virtual void log(Level, std::string_view line) = 0;
    virtual std::string_view version() const = 0;      // the server's
};

// The GPU in turns, for engines that are open side by side: only one of them may have work on the GPU at any time. An
// engine takes its turn before it launches anything, and gives it back when all of that has ended. In between it does
// one unit of work after the other (a round, a part of a prompt) and calls pass() after each. Any thread; several
// threads of one engine may hold its turn together. While the server opens or closes an engine, the engine has the turn.
class Turns {
public:
    virtual ~Turns() = default;
    virtual void take() = 0;                  // waits until the engine has the turn
    // For work no request waits for: takes the turn only if no other engine has it or waits for it, and never waits.
    virtual bool try_take() = 0;
    virtual void give() = 0;                  // once for every take()
    virtual void pass() = 0;                  // lets another engine go first if it is due, and waits for the next turn
    // Another engine waits, or has just worked and will soon want its next turn: keep the unit short where that costs
    // little.
    virtual bool wanted() const = 0;
};

// A turn for as long as this object lives. Without Turns (the engine is alone) it does nothing.
class Turn {
public:
    explicit Turn(Turns* turns) : turns_(turns) {
        if (turns_) turns_->take();
    }
    // Nothing when another engine has the turn or waits for it.
    static std::optional<Turn> if_free(Turns* turns) {
        if (turns && !turns->try_take()) return std::nullopt;
        return Turn(turns, 0);
    }
    Turn(Turn&& other) noexcept : turns_(std::exchange(other.turns_, nullptr)) {}
    Turn& operator=(Turn&&) = delete;
    ~Turn() {
        if (turns_) turns_->give();
    }
    void pass() {
        if (turns_) turns_->pass();
    }

private:
    Turn(Turns* taken, int) : turns_(taken) {}
    Turns* turns_;
};

// A model with its settings: what front(), plan() and open() get. front() uses folder, options and host.
struct Start {
    std::string_view folder;                  // the model's
    const Options* options = nullptr;
    const Device* device = nullptr;           // null for a kernel without a GPU; front(), plan(): also while it is not started
    const Front* front = nullptr;             // of the same folder and options; null in front() and plan()
    Host* host = nullptr;
    uint64_t pool = 0;                        // memory for conversations the server grants; 0: Need::pool_want
    std::string_view store;                   // a folder for this model's saved conversations; empty: none
    Turns* turns = nullptr;                   // null: no other engine is open as long as this one is
    const HeldMemory* freed = nullptr;        // plan(): memory in use that counts as free, because the models that hold it
                                              // are unloaded before this start; null: none
    bool display_may_sleep = false;           // the user lets the display turn off while the engine works: the SDK then
                                              // does not call Gpu::keep_display
};

// A kernel. `commit` names its source in status output. All texts are constants.
struct Kernel {
    std::string_view name, version, commit;
    std::span<const Option> options;
    const Gpu* gpu = nullptr;                 // the GPUs it runs on; null: it uses none
    // Whether the kernel runs on this one of them; the error says why not. Null: on all.
    Result<> (*runs_on)(const Device&) = nullptr;
    // Whether the folder holds a model of this kernel; the error says why not. Reads configuration files only.
    Result<Model> (*probe)(std::string_view folder) = nullptr;
    Result<std::unique_ptr<Front>> (*front)(const Start&) = nullptr;
    // What a start would need. Starts no GPU, reads no weights. An error says why such a start is impossible.
    Result<Need> (*plan)(const Start&) = nullptr;
    Result<std::unique_ptr<Engine>> (*open)(const Start&) = nullptr;
};

// The table of functions for a kernel; `kernel` must stay where it is.
const NibKernel* border(const Kernel& kernel);

}  // namespace nibbler

#ifdef _WIN32
#define NIB_EXPORT __declspec(dllexport)
#else
#define NIB_EXPORT __attribute__((visibility("default")))
#endif

// Makes this file's build a kernel file: defines the one exported function.
#define NIBBLER_KERNEL(kernel)                                                    \
    extern "C" NIB_EXPORT const NibKernel* nibbler_kernel(void);                  \
    extern "C" NIB_EXPORT const NibKernel* nibbler_kernel(void) { return ::nibbler::border(kernel); }
