// border.h - what crosses between the server and a kernel file, in plain C: numbers, pointers with lengths, and one
// table of functions. A kernel's author does not use it directly: kernel.h has the C++ classes, and the SDK
// translates. docs/kernel-interface.md is the contract; the comments here say what each field is.
//
// Rules for everything in this file:
//
// - Growth. NibStr, NibIds, NibOut, NibIdsOut, NibError and NibAlternative never change. Every other struct starts with `size`, the bytes its
//   maker knew. The reader takes what both sides know and leaves the rest at zero, so 0 always means "not said".
//   New fields go to the end. Any other change raises NIB_API.
// - Arrays. In an array of structs the next element lies `size` bytes further, not sizeof bytes.
// - Memory. A pointer is valid during the call that passes it, unless its comment says longer. What one side made,
//   that side frees.
// - Errors. A function that can fail says so by its result and gives one English sentence to its NibError. No C++
//   exception crosses.
// - Text is UTF-8 and has no zero at its end.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// The interface's version. The server loads a kernel only when both have the same one.
#define NIB_API 1u

// A text in UTF-8 and a list of token ids. Whoever passes one owns it; it is valid during the call unless a comment says
// otherwise.
typedef struct NibStr { const char* data; size_t size; } NibStr;
typedef struct NibIds { const int32_t* data; size_t size; } NibIds;

// Where a function puts text it returns. `put` may be called any number of times; the pieces are joined.
typedef struct NibOut { void* to; void (*put)(void* to, const char* data, size_t size); } NibOut;
// The same for token ids.
typedef struct NibIdsOut { void* to; void (*put)(void* to, const int32_t* ids, size_t count); } NibIdsOut;

// Where a function puts why it failed: one sentence and whose fault it is. Called at most once.
enum { NIB_REQUEST = 0, NIB_BUSY = 1, NIB_BROKEN = 2 };   // the request's (400), try again later (503), ours (500)
typedef struct NibError { void* to; void (*set)(void* to, int32_t fault, NibStr sentence); } NibError;

// Objects a kernel makes. The server only hands them back.
typedef struct NibFront NibFront;     // tokenizer and chat format of one model folder
typedef struct NibPrompt NibPrompt;   // one rendered prompt
typedef struct NibParser NibParser;   // the reader of one reply
typedef struct NibEngine NibEngine;   // one loaded model

// ---- what a kernel says about itself -------------------------------------------------------------------------------

// The kinds of an option (kernel.h, enum OptionKind).
enum { NIB_FLAG = 0, NIB_INTEGER = 1, NIB_REAL = 2, NIB_TEXT = 3, NIB_PATH = 4, NIB_CHOICE = 5 };

// One option of a kernel (kernel.h, struct Option).
typedef struct NibOption {
    uint32_t size;
    int32_t kind;              // NIB_FLAG ...
    NibStr name;               // on the command line, without the dashes: "context"
    NibStr key;                // in the settings file: "context"
    NibStr help;
    NibStr def;                // the default as text; empty: the kernel decides
    NibStr choices;            // NIB_CHOICE: the values, separated by '|'
    int32_t changes_output;    // 1: replies differ with this option (it trades exactness for speed or memory)
    NibStr title;              // for forms: "Context length"; empty: programs make one from the name
    NibStr section;            // the name of a flag without which it does nothing, shown together; empty: none
} NibOption;

// One option the user has set.
typedef struct NibSetting { uint32_t size; NibStr name; NibStr value; } NibSetting;

// What is free now, in bytes (kernel.h, struct Memory).
typedef struct NibMemory {
    uint32_t size;
    int32_t one;                      // 1: gpu and ram are the same memory, `ram`
    uint64_t most;                    // GPU memory the driver would still give, slower memory it borrows included; 0: unknown
    uint64_t gpu;                     // of it, what the GPU reads at full speed
    uint64_t ram;                     // the system's memory
    uint64_t mapped;                  // of ram, what the GPU may still map; UINT64_MAX: no such limit
    uint64_t commit;                  // what gpu and ram may still take together; UINT64_MAX: no such limit
} NibMemory;

// What loaded models hold, in bytes (kernel.h, struct HeldMemory).
typedef struct NibHeld {
    uint32_t size;
    int32_t process;                  // 1: all kernel files of the process together, 0: this one alone
    uint64_t gpu, mapped, ram;
} NibHeld;

// What a kernel finds in a model folder.
typedef struct NibModel {
    uint32_t size;
    int32_t max_context;       // tokens the model can take
    NibStr id;                 // valid as long as the kernel file is loaded: the model's name for /v1/models
} NibModel;

// ---- the front -----------------------------------------------------------------------------------------------------

typedef struct NibSampling {
    uint32_t size;
    float temperature;         // 0: always the most likely token
    float top_p, min_p;
    int32_t top_k;             // <= 0: every token
    float presence, frequency; // OpenAI's penalties
    float repetition;          // llama.cpp's; 1: off
    int32_t last_n;            // how many of the latest tokens the penalties look at
    uint64_t seed;
} NibSampling;

// How the model writes a tool call (kernel.h, struct CallFormat).
typedef struct NibCalls {
    uint32_t size;
    int32_t open, close;               // tokens; -1: none
    int32_t blocks;                    // the arguments: 0 one JSON object, 1 a block for each
    NibStr before_name, after_name;
    NibStr before_key, after_key, after_value;
    NibStr end;
    NibIds opening;                    // what always follows `open`
} NibCalls;

// Fixed facts of a model (kernel.h, struct Facts). Valid as long as the front.
typedef struct NibFacts {
    uint32_t size;
    int32_t vocab;
    NibStr model_id;
    int32_t max_context;
    NibIds end_ids;
    int32_t think_open, think_close;   // -1: the model has no thinking
    NibIds wrap_up;
    const NibStr* efforts;
    size_t effort_count;
    const NibSampling* sampling;       // the defaults
    int32_t route_layers, route_experts, route_top_k;
    const NibCalls* calls;             // null: the server cannot hold calls to schemas
} NibFacts;

// Where decoded frames go: 3 bytes per pixel, row by row, one frame per call.
typedef struct NibFrames { void* to; void (*put)(void* to, const uint8_t* rgb, size_t size); } NibFrames;

// A picture or a video of a request (kernel.h, class Media). Valid as long as the prompt made with it.
typedef struct NibMedia {
    uint32_t size;
    int32_t video;             // 0: a picture
    uint64_t content;          // a hash of its bytes
    int32_t width, height;     // in pixels, upright
    int64_t frames;
    double fps;
    const void* media;         // first argument of read
    // Decodes the frames with these numbers, ascending, one put() for each. 1, or 0 and an error. Any thread.
    int32_t (*read)(const void* media, const int64_t* numbers, size_t count, NibFrames frames, NibError error);
} NibMedia;

// How to render a prompt (kernel.h, struct RenderOptions).
typedef struct NibRender {
    uint32_t size;
    int32_t open_reply;            // 1: end with what makes the model answer
    int32_t want_text;             // 1: keep the prompt as text too
    int32_t grammar_writes_calls;  // 1: a demanded tool call is not opened by the prompt
    const NibMedia* media;         // the request's pictures and videos: "media:0", "media:1" ... in its parts
    size_t media_count;
} NibRender;

// What the server may see of a prompt. Valid as long as the prompt.
typedef struct NibPromptView {
    uint32_t size;
    int32_t thinking;          // 1: the prompt ends inside the model's thinking
    NibIds ids;
    NibIds after_thinking;     // written by the server's request right after the thinking (a forced tool call)
    NibStr effort;             // the reasoning effort in use, one of NibFacts.efforts; empty: none
    NibStr text;               // with NibRender.want_text
    int32_t may_think;         // 1: it does not, but the model may open a thinking itself, with NibFacts.think_open
} NibPromptView;

// The kinds of a piece of a reply (kernel.h, enum EventKind).
enum {
    NIB_REASONING = 0, NIB_CONTENT = 1, NIB_TOOL_START = 2, NIB_TOOL_ARGS = 3, NIB_TOOL_END = 4
};

// A piece of a reply (kernel.h, struct Event).
typedef struct NibEvent {
    uint32_t size;
    int32_t kind;              // NIB_REASONING ...
    NibStr text;
    NibStr name;               // NIB_TOOL_START, NIB_TOOL_END: the function's name
    uint32_t call;             // NIB_TOOL_*: the call's index in the reply
    int32_t complete;          // NIB_TOOL_END: 0 when the reply ended inside the call
    NibStr raw;                // NIB_TOOL_END: the whole call as the model wrote it
} NibEvent;

// Where a parser puts its events, one per call.
typedef struct NibEvents { void* to; void (*put)(void* to, const NibEvent* event); } NibEvents;

// ---- the engine ----------------------------------------------------------------------------------------------------

// What an engine can do itself (kernel.h, struct Abilities).
#define NIB_ENDS_THINKING 1u
#define NIB_GRAMMAR 2u
#define NIB_LOGPROBS 4u
#define NIB_ONE_CALL 8u
#define NIB_ROUTES 16u
#define NIB_TRIM 32u
#define NIB_PICTURES 64u
#define NIB_VIDEOS 128u
#define NIB_TOOLS 256u
#define NIB_TURNS 512u

// What a start needs (kernel.h, struct Need). Bytes.
typedef struct NibNeed {
    uint32_t size;
    uint32_t abilities;
    uint64_t device_fixed;
    uint64_t pool_min, pool_want, pool_per_token;
    uint64_t pinned;
    int32_t context, slots;
    double load_seconds;
} NibNeed;

// What the server lends a kernel. The functions may be called from any thread as long as the kernel has a front or an
// engine open.
typedef struct NibHost {
    uint32_t size;
    void* user;                                              // first argument of the functions
    NibStr version;                                          // the server's
    void (*log)(void* user, int32_t level, NibStr line);     // 0: information, 1: warning, 2: error
} NibHost;

// The GPU's turns of one engine (kernel.h, class Turns). Any thread.
typedef struct NibTurns {
    uint32_t size;
    void* user;                          // first argument of the functions
    void (*take)(void* user);
    int32_t (*try_take)(void* user);     // 0: another engine has it or waits for it
    void (*give)(void* user);
    void (*pass)(void* user);
    int32_t (*wanted)(void* user);
} NibTurns;

// A model with its settings (kernel.h, struct Start). front_open uses folder, settings and host.
typedef struct NibOpen {
    uint32_t size;
    NibStr folder;                       // the model's
    const NibSetting* settings;
    size_t setting_count;
    const NibFront* front;               // of the same folder and settings; outlives the engine; null for front and plan
    const NibHost* host;                 // outlives the front and the engine
    uint64_t pool;                       // memory for conversations the server grants; 0: what the plan wanted
    NibStr store;                        // a folder for this model's saved conversations; empty: none
    const NibTurns* turns;               // `user` outlives the engine; null: no other engine is open meanwhile
    const NibHeld* freed;                // for plan: in use, but free before this start; null: none
    int32_t display_may_sleep;           // the display may turn off while the engine works; 0: the kernel may keep it on
} NibOpen;

// A compiled grammar, made by the server (kernel.h, class Grammar). hold() and release() count its users; a state
// belongs to one request and is used by one thread at a time.
typedef struct NibGrammar {
    uint32_t size;
    int32_t start;                       // when it begins: 0 with the reply, 1 after the thinking, 2 after `trigger`
    int32_t trigger;                     // the token id for 2
    void* grammar;
    void (*hold)(void* grammar);
    void (*release)(void* grammar);
    void* (*state_open)(void* grammar);
    void (*state_close)(void* state);
    int32_t (*accept)(void* state, int32_t id);
    void (*rollback)(void* state, int32_t count);
    int32_t (*fill)(void* state, uint32_t* bits, size_t words, int32_t* list, int32_t cap);
    int32_t (*done)(void* state);
} NibGrammar;

// One request (kernel.h, struct Request).
typedef struct NibRequest {
    uint32_t size;
    int32_t max_tokens;
    const NibPrompt* prompt;             // stays open until the request is done
    NibIds more;
    const NibSampling* sampling;
    NibIds stop_ids;
    int32_t top_logprobs;                // -1: none
    int32_t think_budget;                // 0: no limit
    int32_t think_loop;                  // 0: no limit
    NibStr cache_salt;
    int32_t no_cache;
    int32_t one_call;
    int32_t watched;
    const NibGrammar* grammar;           // null: none
    NibIds prediction;                   // the text expected as the reply, for a prompt that is no chat request
} NibRequest;

typedef struct NibAlternative { int32_t id; float logprob; } NibAlternative;   // never changes

// How probable a written token was, and the most probable ones at its place (kernel.h, struct TokenInfo).
typedef struct NibTokenInfo {
    uint32_t size;
    float logprob;
    const NibAlternative* top;
    size_t top_count;
} NibTokenInfo;

// How far a prompt is read (kernel.h, struct Progress).
typedef struct NibProgress {
    uint32_t size;
    int32_t total, cached, processed;
    double ms;
} NibProgress;

// Why a request ended (kernel.h, enum FinishReason).
enum { NIB_STOP = 0, NIB_LENGTH = 1, NIB_CANCELLED = 2, NIB_FAILED = 3 };

// The end of a request (kernel.h, struct Finish).
typedef struct NibFinish {
    uint32_t size;
    int32_t reason;                      // NIB_STOP ...
    int32_t slot;                        // -1: it never ran
    int32_t prompt_tokens, cached_tokens;
    int32_t written, decoded;
    int32_t drafted, drafts_kept, prediction_kept;
    double prompt_ms, write_ms;
    NibStr error;                        // NIB_FAILED
} NibFinish;

// Where a request's tokens go. Called on the engine's thread, one call at a time; must not block. The order is
// progress*, tokens*, done once; after done() has returned the engine does not touch the sink again.
typedef struct NibSink {
    uint32_t size;
    void* user;
    void (*progress)(void* user, const NibProgress* progress);
    void (*tokens)(void* user, const int32_t* ids, size_t count, const NibTokenInfo* info);   // info: null or `count`
    void (*done)(void* user, const NibFinish* finish);
} NibSink;

// What a slot does.
enum { NIB_IDLE = 0, NIB_READING = 1, NIB_WRITING = 2 };

// A place in which a request runs.
typedef struct NibSlot {
    uint32_t size;
    int32_t state;                       // NIB_IDLE ...
    uint64_t request;                    // 0: idle
    int32_t prompt_tokens, read, cached; // `read` counts the cached part in
    int32_t written, max_tokens;
    int32_t context_used;
    int64_t drafted, drafts_kept;
    double first_token_s;                // from submit to the first token; < 0 before it
    double prompt_ms;                    // < 0 while the prompt is read
    float tokens_per_s;                  // the writing speed now
    float tokens_per_round;              // tokens a round writes, the mean so far
    double read_ms;                      // since the read began, while the prompt is read
} NibSlot;

// How the engine is (kernel.h, struct Status).
typedef struct NibStatus {
    uint32_t size;
    int32_t failed;                      // 1: the engine has stopped for good and must be closed
    uint64_t rounds;
    int32_t context, slots, queued;
    int32_t conversations;               // the conversation cache, since the start:
    int64_t lookups, hits, tokens_reused, evictions;
} NibStatus;

// Where the slots go, one per call, in their order.
typedef struct NibSlots { void* to; void (*put)(void* to, const NibSlot* slot); } NibSlots;

// One token's way through the experts; `experts` has route_layers * route_top_k entries, layer by layer, the most
// probable expert first.
typedef struct NibRoute {
    uint32_t size;
    int32_t slot, token;
    uint64_t seq, request;
    const uint16_t* experts;
} NibRoute;

// Where routes go, one per call, the oldest first.
typedef struct NibRoutes { void* to; void (*put)(void* to, const NibRoute* route); } NibRoutes;

// ---- the table -----------------------------------------------------------------------------------------------------

// A kernel file. Every function must be there. "Any thread": also from several threads at once.
typedef struct NibKernel {
    uint32_t size;
    uint32_t api;                        // NIB_API of the SDK the kernel was built with
    NibStr name, version, commit;
    NibStr gpu;                          // the maker of the GPUs it runs on: "nvidia", "amd"; empty: it uses none
    const NibOption* options;
    size_t option_count;

    // Starts the GPU for this file, or finds it started by another kernel file; 1, or 0 and why: there is none, its
    // driver is too old, the kernel is not made for it. Called before every engine_open, by the same thread. The GPU
    // stays started. A kernel without a GPU answers 1.
    int32_t (*gpu_start)(const NibHost* host, NibError why);
    // 1, or 0 where it is not known. After gpu_start.
    int32_t (*gpu_memory)(NibMemory* memory);
    // The same for what is held; `ram` stays 0.
    int32_t (*gpu_held)(NibHeld* held);
    // 1 if the folder holds a model of this kernel, else 0 and why not. Reads configuration files only.
    int32_t (*probe)(NibStr folder, NibModel* model, NibError why);

    // Any thread. Null and an error if the folder's files cannot be read. No GPU.
    NibFront* (*front_open)(const NibOpen* open, NibError error);
    void (*front_close)(NibFront* front);
    // Any thread, on an open front.
    void (*front_facts)(const NibFront* front, NibFacts* facts);
    NibPrompt* (*prompt_chat)(const NibFront* front, NibStr request, const NibRender* render, NibError error);
    NibPrompt* (*prompt_text)(const NibFront* front, NibStr text, int32_t special, NibError error);
    NibPrompt* (*prompt_ids)(const NibFront* front, NibIds ids, NibError error);
    void (*prompt_view)(const NibPrompt* prompt, NibPromptView* view);
    void (*prompt_close)(NibPrompt* prompt);
    void (*encode)(const NibFront* front, NibStr text, int32_t special, NibIdsOut ids);
    NibStr (*token_bytes)(const NibFront* front, int32_t id);           // valid as long as the front
    int32_t (*token_special)(const NibFront* front, int32_t id);
    // One thread at a time per parser. The prompt must stay open as long as its parser.
    NibParser* (*parser_open)(const NibFront* front, const NibPrompt* prompt);
    void (*parser_close)(NibParser* parser);
    // Bits: 1 this token ended the reply, 2 the next one belongs to the thinking.
    int32_t (*parser_push)(NibParser* parser, int32_t id, NibEvents events);
    void (*parser_finish)(NibParser* parser, NibEvents events);

    // Any thread. 1, or 0 and why such a start is impossible. Reads no weights and starts no GPU. `detail`: the need
    // by part, one JSON object.
    int32_t (*plan)(const NibOpen* open, NibNeed* need, NibOut detail, NibError error);
    // Loads the model; returns when it can take requests. Null and an error if it cannot.
    NibEngine* (*engine_open)(const NibOpen* open, NibError error);
    // No request may be running. Saves what is to be saved, stops the engine's threads and frees all its memory.
    void (*engine_close)(NibEngine* engine);
    // Any thread, on an open engine. What a prompt with pictures or videos needs before submit: decodes them, runs the
    // model's encoder and waits for it. 1, or 0 and an error.
    int32_t (*prepare)(NibEngine* engine, NibPrompt* prompt, int32_t cache, NibError error);
    // Any thread, on an open engine. The request's number, never 0 and never used twice; or 0 and why it was refused:
    // then the sink is not called.
    uint64_t (*submit)(NibEngine* engine, const NibRequest* request, const NibSink* sink, NibError error);
    void (*cancel)(NibEngine* engine, uint64_t request);
    void (*status)(const NibEngine* engine, NibStatus* status, NibSlots slots);
    void (*extras)(const NibEngine* engine, NibOut json);
    uint64_t (*trim)(NibEngine* engine, uint64_t bytes);                // gives back 0 without NIB_TRIM
    // The records after `since`, oldest first, at most `most`; the return value is the next `since`. None without
    // NIB_ROUTES.
    uint64_t (*routes)(const NibEngine* engine, uint64_t since, size_t most, NibRoutes routes);
} NibKernel;

// The one function a kernel file exports. The table is valid as long as the file is loaded.
typedef const NibKernel* (*NibEntry)(void);
#define NIB_ENTRY_NAME "nibbler_kernel"

#ifdef __cplusplus
}
#endif
