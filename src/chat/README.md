# src/chat - the Qwen4 chat format

Library target `fp4_chat` (standard library only; links `fp4_json` and `fp4_text`). Two halves:

- **Encoder** (`chat.h`): an OpenAI-style chat request, parsed by `fp4_json`, becomes the exact prompt token ids, cut
  into the segments the checkpoint's encoder (`encoding_qwen4.py`) tokenizes one by one, with the token offsets of
  every turn. The request is read as Basalt 0.7.1's front end reads it (`serve/frontend.py`, `openai_to_messages`).
- **Parser** (`parser.h`): the model's reply, fed one token id at a time, becomes events: reasoning text, answer
  text, tool calls (start, argument pieces, end) and the end of the reply. It follows Basalt's `Qwen4Parser`.

Tests: `tests/chat` (target `chat_tests`). Build: `build.cmd chat src/json+src/text+src/chat+tests/chat`.

## Interface

`src/chat/chat.h`, namespace `fp4::chat`:

| What | Meaning |
|---|---|
| `Encoder(tok, EncoderOptions)` | One per server; thread-safe. Precomputes the ids of the fixed parts of the format. Options: `default_effort` (high), `cache_bytes` (256 MB), `cache_min_bytes` (256). |
| `encode(request, prompt, &error, EncodeOptions)` | `request` is the root object of the body. Fills `prompt`; `false` with one sentence for an HTTP 400 in `error`. `EncodeOptions`: `want_text` (also fill `Prompt::text`), `add_generation_prompt` (true). |
| `Prompt` | `ids`; `turns` (message index or `kServerTurn` / `kGenerationPrompt`, role, `token_begin`/`token_end`); `segments` (token and byte range, `special`); `media` (image/video parts: message, part, index of the pad token, the part as sent); `tools` (`ToolSpec`: name and function object, views into the request); `text`; `effort`, `thinking()`; `preserve_thinking`; `tool_choice`, `forced_tool`; `cached_bytes`. Reuse one `Prompt` per connection: its scratch makes later encodes allocation-free. |
| `Encoder::forced_opening(name)` | For `tool_choice` required (one tool) or named: `"<tool_call>\n<function=NAME>\n"`, which the server feeds to the model and to the parser (`encode_with_special`). An empty name gives `"<tool_call>\n<function="`. Required among several tools (`forced_tool` empty) opens with `"<tool_call>\n<function"` and the model writes the name, held to the offered names by `CallNames` (below). |
| `cache_stats()`, `clear_cache()` | The segment cache: hits, misses, entries, bytes, evictions. |

`src/chat/media.h` (images and video, docs/spec/16 section 2.2 and 3.4; the server calls it after `encode`):

| What | Meaning |
|---|---|
| `MediaShape` | One per `Prompt::media` entry, in order: `groups` (1 for an image; a video's frame groups), the merged grid `gh` x `gw` (patches / 2 each way), `stamps` (a video's `"<t.t seconds>"` per group, from src/media `timestamp_text`; empty for an image). |
| `expand_media(prompt, shapes, tok, spans, &error)` | Widens the prompt in place: an image's one `<\|image_pad\|>` becomes `gh*gw` of them; a video's `<\|vision_start\|><\|video_pad\|><\|vision_end\|>` becomes, per group, `stamp <\|vision_start\|>` + `gh*gw` `<\|video_pad\|>` + `<\|vision_end\|>` (the checkpoint's processor nests the group markers inside the outer ones; the replacement is tokenized with special tokens as one string, as its processor does). `spans` gets one `MediaSpan` per image or video group (`cell` = index of its first pad, `gh`, `gw`, `media`, `group`), ascending. `segments` and `turns` move with the ids; the widened marker stays one special segment; `media[k].token` becomes the first pad of the part. `text` and byte offsets keep the marker form. `false` with one sentence in `error` (prompt unchanged) for: a shape count unlike `media`, a pad that is not one `<\|vision_start\|> pad <\|vision_end\|>` (e.g. a prompt widened before), an empty grid, an image with more than one group, a video whose stamps are not one per group or a stamp holding vision tokens, a part of more than 2^24 rows (a video's groups together), or more than 2^31 ids. |

`src/chat/call_names.h` (GitHub issue #16; the engine side is src/engine README "Call names"):

| What | Meaning |
|---|---|
| `TokenIndex(tok)` | The base tokens sorted by their bytes, so every set of tokens that begin with the same bytes is one range (`narrow`). One per server, built on first use (46-97 ms), read-only after. |
| `CallNames::build(index, names)` | The automaton for `"=" + name + ">"` over token ids: per state the allowed ids (ascending) and the state each leads to (`next`: >= 0, `kDone` when the text has reached a name's `">"`, `kDead` outside the names). A token is allowed when its bytes stay on the way to some name, or reach a name's `">"` and go on with anything (`">\n"` is one token). Empty names, names with `>` or a line break (the parser could not read them back) and repeats are left out; false when none is left. At most `kMaxIds` (2,048, the head's candidate list) ids per state: a state with more keeps the tokens inside the names first, then those ending at `">"`, then the shortest running past it. |
| `allowed(state)`, `next(state, id)`, `states()`, `names()`, `largest()` | State 0 is the text right after the opening. `next` is a binary search in the state's ids. |

`src/chat/parser.h`:

| What | Meaning |
|---|---|
| `Parser(tok)`, `reset(thinking, tools, unknown, think_calls)` | One per generation, reused. `thinking`: the prompt ends in an open `<think>` (`Prompt::thinking()`). `tools`: `Prompt::tools`; their schemas decide which values stay text. `unknown` (default `Unknown::call`): what a call to a name outside `tools` becomes. `think_calls` (default true): false keeps a `<tool_call>` in the thinking as thinking text (`tool_choice` required or named). |
| `push(id, events)` | `events` is cleared and gets what the token produced; the views stay valid until the next call. Returns true when the token ended the reply (`<\|im_end\|>`, `<\|endoftext\|>`). |
| `finish(reason, events)` | The reply ends without an end token (`EndReason::length`, `cancelled`): flushes held bytes, closes an open call, sends `end`. |
| `Event` | `reasoning` / `content` (text), `tool_start` (text = name), `tool_args` (a piece of compact JSON), `tool_end` (text = the arguments as `json.dumps`; `raw` = the call as written: `"<tool_call>"`, the body and `"</tool_call>"` when it came; `complete` false for a call cut off), `end` (`reason`). `call` is the call's index. |
| `finish_reason()` | `"tool_calls"`, `"length"` or `"stop"` (rule below). Also `ended()`, `in_thinking()`, `calls_complete()`, `call_cut()`. |

### Usage

```cpp
#include "src/chat/chat.h"
#include "src/chat/parser.h"

fp4::chat::Encoder encoder(tok);                     // once; tok is the loaded fp4::text::Tokenizer
fp4::chat::Prompt prompt;                            // per connection, reused
std::string error;
if (!encoder.encode(doc.root(), prompt, &error)) return http_400(error);
std::vector<fp4::text::TokenId> start = prompt.ids;
if (!prompt.forced_tool.empty())                     // tool_choice made the call: start it for the model
    tok.encode_with_special(fp4::chat::Encoder::forced_opening(prompt.forced_tool), start);

fp4::chat::Parser parser(tok);                       // per slot, reused
parser.reset(prompt.thinking(), prompt.tools);
std::vector<fp4::chat::Event> events;
for (fp4::text::TokenId id : opening_and_generated) {    // the opening's ids first, then the model's
    const bool over = parser.push(id, events);
    for (const fp4::chat::Event& e : events) send(e);    // reasoning_content / content / tool_calls deltas
    if (over) break;
}
if (!parser.ended()) { parser.finish(fp4::chat::EndReason::length, events); for (auto& e : events) send(e); }
finish(parser.finish_reason());
```

## Design in ten lines

1. Reading the request builds a flat list of messages, parts and calls in reused vectors; no copy of client text
   except a call's rendered body and the tools' JSON, which go into an arena of stable blocks.
2. Rendering produces segments: pointers into the request (or the arena) plus a tag for fixed format text.
3. Fixed segments (22 of them: headers, tool block, effort sentences, the call example) were tokenized once by the
   constructor; their ids are copied.
4. Client segments shorter than 256 bytes are tokenized each time; longer ones go through a cache keyed by a 64-bit
   hash of their bytes, which compares the stored bytes on a hit (a collision costs a tokenization, never an id).
5. The cache is an LRU list under one mutex with a byte budget; one entry may use at most a quarter of it. A resent
   conversation tokenizes only its new messages: measured 2 MB in 0.34 ms instead of 8.4 ms.
6. The parser reads control tokens by id; their text written as ordinary tokens stays text. A token that ends a
   character the previous token began is joined first (`Utf8Stream`); a control token flushes a cut character as
   U+FFFD.
7. Inside a call the body is kept as text and scanned incrementally: every search keeps its cursor between tokens
   (the end of a value, quoted calls, `</function>`), so a reply of any length costs time linear in its bytes.
8. A string value streams as it arrives; held back are only a final `\n` and the end that could still become
   `</parameter>`. Other values are sent whole when they end.
9. The thinking's code state (fences, indented blocks, backtick spans) is kept in counters per line, so the rule
   "a call in the thinking opens only at the start of a line outside code" costs one pass.
10. Hostile input: no recursion beyond fixed depths (schemas 8 union levels, 32 `$ref` hops, JSON equality 300),
    tool schemas indexed by hash and built once per reply, merged enums bounded; every scan bounded by the input.

## How it works

The rules below are what the code does; they are meant to be detailed enough to write the spec
(`docs/spec/09-tokenizer-chat.md`) from. "Python whitespace" is `str.isspace()` (ASCII `\t\n\v\f\r`, space,
`\x1c`-`\x1f`, `\x85`, `\xa0`, U+1680, U+2000-U+200A, U+2028, U+2029, U+202F, U+205F, U+3000); `strip` is Python's
`str.strip()` with that set.

### 1. Reading the request

**Thinking level.** The model knows `off`, `low`, `high`, `xhigh`. Read in this order; any "off" wins:

1. `reasoning_budget` (llama.cpp): a whole number, else 400. 0 = off; negative = max; <= 2048 low; <= 8192 medium;
   larger high.
2. A word: `reasoning_effort` if truthy, else `reasoning.effort` (Responses style). Empty or null: nothing. `false`:
   off. Strings are stripped and lower-cased: `none off disabled false no_think` = off, `minimal`, `low`, `medium`,
   `high`, `xhigh max maximum` = max. Anything else (also a number or `true`) is a 400: "unknown reasoning effort
   ...: use none, low, medium, high or max".
3. `reasoning.enabled == false`, top-level `enable_thinking == false`: off.
4. `chat_template_kwargs` (must be an object or null, else 400): `reasoning_effort` read as in 2 (it overrides the
   level); `enable_thinking` falsy (when `thinking` is absent) or `thinking` falsy: off; `preserve_reasoning` and
   `preserve_thinking`: a boolean or null, else 400 (default true).
5. Result: off or minimal -> `off`; low -> `low`; medium, high -> `high`; max -> `xhigh`; nothing said -> the
   encoder's default (`high`).

**Tools.** `tools` falsy: none. Otherwise a list of objects (else 400). Each: if `type == "function"` and it has
`function`, that object, else the tool object itself, is the function; it needs a non-empty string `name` and
`parameters` that is an object or null (else 400). `ToolSpec.function` is that function object.

**tool_choice.** null / `"auto"` / `{"type": "auto"}`: automatic. `"none"` / `{"type": "none"}`: the tools are left
out of the prompt (and the parser gets none). `"required"` / `{"type": "any" | "required"}`: needs a tool (400
otherwise); with exactly one tool `forced_tool` is its name. `{"type": "function" | "tool" | "custom"}` with
`function.name` or `name` (prefixed `namespace.` if given): must name a tool, `forced_tool` = that name. Other
values: 400.

**Messages.** `messages` must be a list of objects. Roles: `system`, `developer` (= system), `user`, `assistant`,
`tool`; others 400. Content: null = nothing; a string = one text part; a number or boolean = its JSON; an object =
one part; a list = parts. A part: a string is text; an object with `type` null, `text` or `input_text` is text
(`text` must be a string or null); `image_url`, `input_image`, `image` is an image; `video_url`, `input_video`,
`video` a video; any other part is dropped (audio included).

**Assistant extras.** Thinking: `reasoning_content` if the key is present (even null), else `reasoning`; a string;
a list of strings / text parts / other values (as JSON) joined; any other value as JSON. `tool_calls`: falsy = none;
otherwise a list of objects, each `function` (or the call itself) with a non-empty string `name`. `arguments`: a
string that is blank -> no arguments; JSON text -> its value; other text stays the string; null -> none; an object ->
its members in order; any other value -> one parameter named `arguments`. A call's `id` matters only for ordering.

**Tool-result order (Basalt's rule).** A run of consecutive `tool` messages right after an assistant message is put
into the order of that assistant's calls only if it is complete and unambiguous: as many results as calls, every
call id and every `tool_call_id` a non-empty string, no id twice on either side, the same set of ids. Otherwise
the run keeps its order. Nothing else moves.

**Late system messages.** A system message after the first message stays a system turn (the checkpoint's encoder
and template); Basalt makes it a user turn.

**Preserve thinking.** With `preserve_*` false, the thinking of every assistant message before the last user
message is dropped (with no user message, all is kept).

### 2. The prompt

Segments in order; **S** = special (tokenized with control-token text recognised), **D** = data (plain: control-token
text stays text). Empty segments are left out. No token spans two segments.

```
S "<|im_start|>system\n"
D "Reasoning effort is set to {off|low|high|xhigh}."
if tools:
  S "\n\n"
  S "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
  per tool:  D json.dumps(T, ensure_ascii=False)     S "\n"
  S "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
  S "<tool_call>\n"
  D "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n"
  S "</tool_call>"
S "<|im_end|>\n"
per message:
  system/user:  S "<|im_start|>ROLE\n"   parts   S "<|im_end|>\n"
  tool:         S "<|im_start|>tool\n"   parts   S "\n<|im_end|>\n"
  assistant:    S "<|im_start|>assistant\n"  S "<think>"  D strip(thinking)  S "</think>"
                parts (outer white space stripped, see below)
                per call:  S "<tool_call>\n"  D body  S "</tool_call>"
                S "<|im_end|>"  S "\n"
generation prompt:  S "<|im_start|>assistant\n"  S "<think>"  [S "</think>" when off]
```

- Parts: each text part is its own D segment; an image is S `<|vision_start|><|image_pad|><|vision_end|>`, a video
  S `<|vision_start|><|video_pad|><|vision_end|>` (`Media::token` = index of the pad). `expand_media` widens them
  afterwards to the picture's rows (Interface).
- Tool shown (`T`): a function object that itself has `type: "function"` and a `function` member is shown as it is;
  one with a `function` member shows `{"type": "function", "function": <that member>}`; any other is wrapped:
  `{"type": "function", "function": <object>}`. `json.dumps` default separators `", "`, `": "`.
- Assistant content: the first text segments are `lstrip`ped until one is non-empty or a media part comes; the last
  ones `rstrip`ped from the end the same way. Inner white space and the thinking's inside stay.
- Call body: `"<function=" NAME ">\n"`, per argument `"<parameter=" KEY ">\n" VALUE "\n</parameter>\n"`, then
  `"</function>\n"`. VALUE is a string as it is, anything else `json.dumps(v, ensure_ascii=False)`.
- With `add_generation_prompt` false the prompt ends after the last message.

### 3. Reading the reply

**Tokens.** `</think>` (248069), `<tool_call>` (248058) and `</tool_call>` (248059) act by id. `<|im_end|>`
(248046) and `<|endoftext|>` (248044) end the reply (`end`, reason stop); tokens after the end are ignored.
`<think>` (248068) is text. Any other token is its bytes, joined into whole UTF-8 characters; a control token
flushes an unfinished character as U+FFFD.

**States.** The reply starts in the thinking if the prompt ended in an open `<think>`, else in the answer.

- Thinking: text is `reasoning`. `</think>` ends it. `</tool_call>` is text. `<tool_call>` opens a call only if the
  current line holds only white space so far and is not code (below), and only once the text after it, left-stripped,
  starts with `<function=`; until that is known nothing is sent, and if it does not, `<tool_call>` and the held text
  are reasoning. A call opened in the thinking ends the thinking early: text after the call stays `reasoning` up to
  `</think>`. Not at all (`<tool_call>` is reasoning) when `Parser::reset`'s `think_calls` is false (the server's
  request forces its call after the thinking: `tool_choice` required or named), nor with no tools and `Unknown::text`
  (no call could be valid). A call opened in the thinking that turns out to be none (invalid, below, or `</think>`
  before its name's `>`) is reasoning, and the reply is back in the thinking as if the `<tool_call>` had opened
  nothing; until its name is decided `in_thinking()` stays true, so the server's thinking budget and
  `reasoning_tokens` never take such a body for the answer.
- Answer: text is `content`; `</think>` and `</tool_call>` are text; `<tool_call>` opens a call.
- After a call, `\n` characters at the start of the following text are dropped; after a call that became text they
  are text too.

**Code in the thinking** (Basalt's CodeTracker, per line). A line whose first non-white run is 3 or more backticks or
tildes opens a fence, unless a run of 3 of that character follows later text on the line; a fence closes on a line
that starts with a run of the fence character at least as long, with only white space after it. A line starting
with a tab or 4 spaces is code when the line before was blank or itself such code. Backtick runs: an odd number of
runs so far on the line opens an inline span; if earlier lines of the paragraph left an odd number open and the
last of them ended in a backtick, the span stays open on this line until another run closes it. A blank line ends
the paragraph.

**The call body** (the text between `<tool_call>` and `</tool_call>`):

1. Left-stripped, it must start with `<function=`; the name runs to the first `>`. Otherwise (or if the body ends
   first) the call is invalid: `"<tool_call>"`, the body and `"</tool_call>"` are sent as text (content, or
   reasoning after a call in the thinking), as soon as that is known. `Parser::reset`'s `Unknown` (2026-12-23; the
   server's choice, src/server/README.md "Tool calls") makes a name outside the request's tools invalid too:
   `text` every such name, `name_like` one that is not a function name (`tool_name_like`: letters, digits, `_`,
   `-`, `.`, 1 to 128 bytes); `call` (the default, Basalt's rule) none.
2. Between parameters: white space is skipped; `<parameter=NAME>` opens one; `</function>` ends the arguments; other
   text is skipped up to the next of those two tags; the end of the body ends the arguments, also inside a tag
   that never closes (`<parameter=x` at the end).
3. A value starts after the `>` and one `\n` if there is one. It ends at the first `</parameter>` that
   - is followed, after white space, by the end of the body, `</function>`, or `<parameter=OTHER>`, where OTHER must
     differ (stripped) from this name if the parameter is text or not declared (the same name again is text inside
     the value); text after it means the tag is part of the value; and
   - is not inside a quoted call: each `<function=X>` (X without `<`, `>`, white space) inside the value that is
     followed by white space and `<parameter=` or `</function>` opens one, each `</function>` closes one; the tag
     counts only if openings before it are not more than closings.
   If none qualifies, the first one that met only the first condition is used; if there is none either, the value
   runs to the stripped end of the body. One `\n` before the end is removed.
4. What a value is, by the tool's schema for that parameter (`schema.cpp`, Basalt's `_text_kinds` and
   `_tool_properties`): text if the schema is an all-string non-empty enum, `type: "string"`, a type list with
   `"string"`, or a single `anyOf` / `oneOf` / one-branch `allOf` of plain string/null types. Parameters given only
   as `oneOf`/`anyOf` object variants (local `$ref` followed) are merged across variants as Basalt merges them.
   - text, not nullable: the value as a string;
   - text and nullable: `null` if the stripped value is `null`, else the string;
   - otherwise (not text, or not declared, or unknown tool): JSON if it parses (strict JSON: no `NaN`), else the
     string.
5. Final arguments (`tool_end`): `{"k": v, ...}` as `json.dumps(ensure_ascii=False)` prints it; a repeated
   parameter keeps its first place and takes the last value.

**Streaming a call.** `tool_start` (the name) when the `>` after it arrives, then `tool_args` pieces that join to
compact JSON: `{`; per parameter `"key":` (with a leading `,` after the first; keys escaped ASCII-only); a text
parameter that is not nullable: `"`, the value escaped ASCII-only as it arrives, `"`; any other value whole when it
ends (spaced `json.dumps`); `}`. These are exactly Basalt's pieces (`tests/golden/basalt/agent/*_stream.json`).
Joined and read as JSON they equal the final arguments (a repeated key appears twice; JSON readers keep the last).

**The end.** At an end token or `finish()`: held bytes are flushed; a call still open whose arguments were complete
(`</function>` seen, only `</tool_call>` missing) is a complete call; one cut earlier ends with `tool_end`
`complete = false`, its arguments as far as they were read and `raw` = `"<tool_call>"` + body (a complete one's
`raw` ends with `"</tool_call>"` when that came); an open call with no
name yet is text. `finish_reason`: `"length"` for the token cap; `"tool_calls"` when an end token came after at
least one call and every call is complete; else `"stop"`.

### 4. Where the sources differ, and what was chosen

| Point | Checkpoint encoder | Template (`tokenizer-compat`) | Basalt 0.7.1 | Here |
|---|---|---|---|---|
| Tool-result order | sorts runs by call id also when partial, with duplicates, numeric ids as text, ids from earlier runs; falls back to a result's `id` | like the encoder, but only text-only runs, no `id` fallback | complete, unambiguous runs only | Basalt (the ported test cases name each difference) |
| Arguments that are not JSON / not an object | error (`strict_arguments`); list of objects merged | error | `{"arguments": value}` | Basalt |
| Late system messages | system turn | system turn | user turn | system |
| `reasoning` (instead of `reasoning_content`) | read | not read | dropped | read |
| `reasoning_content` that is not a string | read (parts joined, else JSON) | - | 400 | read as the encoder does |
| Bare string content parts | text | - | dropped | text |
| Content that is a number or boolean | its JSON | - | 400 | its JSON |
| Document parts (PDF and the like) | - | - | their text and page images | dropped |
| Malformed calls in the reply | - | - | streamed and final readings can differ (call start without stripping, garbage between parameters, a cut `<parameter=`, NaN) | one reading, the rules above |
| Tool order | as sent | as sent | `stable_tool_order`: a tool set sharing at least half its names with one seen before keeps that order (prefix caching) | as sent |

## Measurements

`chat_tests` on this machine (N1X, MSVC Arm64, Release), speed runs pinned to one fast core, with other agents
busy on the machine (2026-12-08):

| What | Result |
|---|---|
| A 2.0 MB agent conversation (2,933 segments, 583,000 tokens): JSON parse | 0.56 ms |
| Tokenizing its segments alone (the floor) | 8.2 to 8.4 ms |
| `encode` without the cache | 8.2 to 8.6 ms: within 0.2 ms of the floor (rendering and copying cost about 0.3 ms, below the run-to-run noise) |
| `encode` with every long segment cached (the same conversation resent) | 0.34 ms |
| The conversation resent with one more message (12 KB) | 0.40 ms |
| Cache memory for it | 526 entries, 4.1 MB (text and ids) |
| Parser, answer text / thinking (code tracked) / a call's string value | 37 / 27 / 45 M tokens per second |
| Parser, hostile call values (`</parameter>` followed by text, quoted calls never closed, cut tags), 140 K to 1.2 M tokens | 20 to 25 ns per token, linear (4x the size takes 4x the time) |
| Parser, 29 MB of hostile tool schemas (200,000 parameters; 256 variants x 400 differing parameters), 2,000 calls naming them | 147 ms (each schema built once per reply) |

## Tests

`build\chat\bin\chat_tests.exe [model dir] [goldens] [cases] [parser] [speed] [media] [names]`, about 2.7 s (the model
dir is `D:\Nibbler\RadixArk-Qwen4-35B-A3B-NVFP4` since 2026-12-11):

- **goldens** (`tests/golden/basalt`): all 35 chat-format requests (chat 14, score 4, copy 4, agent 13) encode to
  Basalt's `prompt.token_ids` and text, segment by segment (546 segments, 30,026 tokens). All 31 captured replies
  (27 with output ids, 4 streamed twins of them) parse to Basalt's reasoning, content, tool calls and finish reason;
  the 5 streams match Basalt's event stream chunk by chunk (each of Basalt's chunks is one or more whole pieces of
  ours, same kind, same text).
- **cases** (`tests/chat/cases.json`, written by `python -I tests/chat/gen_cases.py`, a second implementation of
  section 2 in Python): 300 random conversations (all content shapes, Unicode white space, control-token text in
  data, calls with every argument shape, media, effort spellings, tool shapes, tool_choice) plus 20 with late system
  messages as user turns; the 156 tool-order cases of the checkpoint's `test_compat_tool_order.py` with Basalt's
  expected order (x4: preserve thinking on/off, generation prompt on/off); 21 invalid requests that must be
  refused. Every segment's text and kind must match and its ids must be its text tokenized alone; a second encode
  from the cache must give the same ids. Then 8 threads share one encoder with a 64 KB cache (constant eviction)
  and must reproduce every prompt of an encoder without a cache.
- **parser**: 300 round trips (an assistant turn with thinking, answer and up to 3 calls rendered by the encoder and
  fed back) and the same replies fed byte by byte and with each token cut in two at every byte (6,689 feeds); 28
  hand-made replies, each also byte by byte (unterminated calls at an end token and at the cap, missing
  `</function>`, garbage bodies, names that never close, values by schema, repeated parameters, unknown tools,
  `</parameter>` inside values, quoted calls, calls in the thinking at line start / mid-line / in a fence, control
  text where it means nothing, cut characters); string-value hold-back; a forced call; 27 checks of unknown names and
  calls in the thinking (a complete call's `raw` text, with and without its `</tool_call>`; a name in pieces with its
  `>` in a later token, as tokens and byte by byte, under
  `name_like`, `text` and with no tools; names of 128 and 129 bytes; an offered non-ASCII name and one not offered;
  the newlines after a call that became text; in the thinking with no tools and `Unknown::text`, with `think_calls`
  false and true, without the name's `>` before `</think>`, a name that is no function name: thinking text and
  `in_thinking()` true at every token up to `</think>`); 4,000 random token streams
  (tag pieces, control tokens, any id) checked for invariants (final arguments are a JSON object printed as
  `json.dumps` prints it; streamed pieces read as the same JSON; every call carries its `raw` text; valid UTF-8;
  byte-by-byte feeding reads the same).
- **speed**: the table above, with checks that hostile inputs stay linear and encoding costs under 10 ms beyond
  tokenizing. These are timing checks: with other agents' builds busy on the machine (2026-12-11) one run in five
  failed "encoding costs 117 ms beyond tokenizing" and passed when run again.
- **media** (`media_tests.cpp`, 67 checks): every case against ids built by hand from the reference's rules: one
  image 2 x 3 (spec 16 3.4 example 1) and widening it twice refused; three images in two user turns (8 x 8, 4 x 16,
  13 x 7) with their exact cells; images in the system, user and tool turns between texts (the turns decode to the
  same text with the pads widened); a video of 3 groups 2 x 2 with stamps `<0.3 seconds>`, `<1.4 seconds>`,
  `<2.6 seconds>` beside an image (the nested markers, each stamp's ids equal to the stamp tokenized alone);
  7 refusals that leave the prompt as it was; a prompt without media unchanged. Cost: 20 images of 4,096 rows
  (82,307 ids) widened in 0.2-0.3 ms.
- **names** (`call_names_tests.cpp`, 2026-12-22, 76 checks): six tool names (`zq_lookup_city_weather`, `xx_fetch`, `read_file`, `read`,
  `run_command`, `größe_ä`) plus three left out (one with `>`, an empty one, a repeat). In every state, every
  id of the vocabulary is checked against a plain rule (its bytes on the way to a name, or ending a name's `">"`):
  allowed exactly when the rule says so, with the state the rule gives (sound and complete). Each name as the
  tokenizer spells it walks to `kDone`; 4,000 random walks through allowed ids all end in an offered name and reach
  every name; `"=read"` goes on with `">"` and with `"_"`; `"=write_file"` and end tokens are refused. 61 states,
  1,361 allowed ids in all, the largest state 203, state 0 allows 7. Build: 6 names 0.29-0.35 ms; 128 long names
  (`mcp__workspace_server__read_resource_N` and the like) 0.8-1.3 ms, 194 states, the largest 206 ids.

`fp4_json` and `fp4_text` were used unchanged; no defect was found in them.

## Open points

- `CallNames` holds the name only for a forced call among several tools; `tool_choice` auto, the arguments and
  `response_format` stay free (no grammar).

- Only the OpenAI chat request shape is read here; the Anthropic Messages and OpenAI Responses dialects are mapped
  onto it by the server (src/server dialects.cpp, images included).
- `expand_media` keeps `Prompt::text` in the marker form (one pad per part): a caller that shows the text sees the
  unwidened prompt.
- Basalt's `stable_tool_order` (state across requests: reorder tools as an earlier request listed them, so the
  prompt prefix can be reused) is not implemented; it belongs to the server's prefix cache, not to this library.
- Document content parts (Basalt expands PDFs into text and page images) are dropped.
- The goldens hold no reply with a malformed call, a call in the thinking or a cut call: those rules come from
  reading Basalt's parser, checked only by the hand-made tests here.
- `cases.json` (3.5 MB) checks this encoder against a second implementation by the same author; it guards the
  C++ against slips, not the reading of the sources. Basalt's goldens are the independent check.
