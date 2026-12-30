# The HTTP API

`http://127.0.0.1:8080` unless `--host` and `--port` say otherwise. Bodies are JSON in UTF-8. What a client knows of
OpenAI, Anthropic or llama.cpp works here as it is; the tables below are complete.

| Route | Does |
| --- | --- |
| `POST /v1/chat/completions` | answers a conversation: OpenAI's chat API |
| `POST /v1/messages` | the same in Anthropic's API |
| `POST /v1/responses` | the same in OpenAI's Responses API; nothing is stored between requests |
| `POST /v1/completions` | continues a text |
| `POST /v1/messages/count_tokens`, `/apply-template`, `/tokenize`, `/detokenize` | prompts and tokens, without an answer |
| `GET /v1/models`, `/models` | the models and which one is loaded |
| `POST /models/load`, `/models/unload` | loads and unloads a model |
| `GET /health` (also `/api/health`), `/props`, `/slots`, `/metrics`, `/v1/status` | how the server and a model are |
| `GET /api/models`, `/api/kernels`, `/api/memory`, `/api/monitor`, `/api/agents`, `/api/agents/detail`, `/api/routes` | what the dashboard shows |
| `GET /`, `/dashboard` | the dashboard, a web page |

## Who may use it

- **A key.** With `--api-key` every route but `/health` and the dashboard's page needs `Authorization: Bearer <key>`
  or `x-api-key: <key>`; else 401. The three rules below are then off, because the key says who is asking.
  A server behind a proxy needs a key: without one it takes the proxy for the client.
- **Host names.** Without a key, the `Host` a request names must be an address, `localhost`, this computer's own name
  or one of `--allowed-host`; else 403. A foreign web page could otherwise point a name of its own at this computer.
- **Web pages.** Without a key, a page (a request with `Origin`) may only come from this computer or from a
  `--trusted-origin`, and must send `application/json`; else 403 or 415. The answers to such a page, and to any page
  when there is a key, carry the CORS headers that let its browser read them. Programs send no `Origin` and are not
  affected.
- **Loading and unloading** without a key is only for programs on this computer. A request that came through a proxy
  (`Forwarded`, `X-Forwarded-For`) counts as foreign.

## Errors

| Status | When |
| --- | --- |
| 400 | a field is wrong, or the model does not have what it asks for; nothing has run |
| 401, 403, 415 | see above |
| 404 | no such route, or no such model |
| 405 | the route exists, with another method |
| 409 | the model answers requests and cannot be unloaded now |
| 500 | the reply failed |
| 501 | a part of OpenAI's API this server does not have |
| 503 | no room now (memory for pictures), the model could not be loaded, it has stopped working, or the server is ending |

`{"error":{"type","message","param","code"}}`; `param` names the field if one is wrong. `/v1/messages` answers in
Anthropic's form, with `"type":"error"` around it. In a stream that has begun, an error is an event with the same object;
a stream of chat or text completions still ends with `[DONE]` after it.

## Which model answers

`model` in a request names it, by the id in `/v1/models`. A name nobody knows, and no name, mean the default model, so
that a tool with a fixed name in it works; with `--unknown-model error` an unknown name is a 404.

One model is loaded at a time, or several where [settings.md](settings.md) says so. A request for another one waits
until the requests that run have ended, then the server unloads the one and loads the other. Requests are taken in the
order they came: a second request for the first model waits behind the change. A stream gets comments (`: waiting for
the model`) meanwhile, so that no connection times out. With `--switch-on-request off`, or `?autoload=0` for one
request, a request for a model that is not loaded is refused instead (400). A model of which the server knows that it
cannot be loaded does not push out the loaded one: its requests get a 503 with the reason.

## Generating

### Fields of every generating route

For `/v1/messages` and `/v1/responses` these are the fields their own ones are translated to; where an API has a name of
its own (`max_output_tokens`, `stop_sequences`, `thinking`, `text.format`), that is the one to send. Unknown fields are
ignored. A field whose value would change the reply and that cannot be done is refused.

| Field | Meaning | Default |
| --- | --- | --- |
| `stream` | events instead of one reply | `false` |
| `stream_options.include_usage` | a last event with the token counts | `false` |
| `max_completion_tokens`, `max_tokens` | the most tokens of the reply, thinking included; -1 or 0: what is left of the context. More than that is refused, never shortened | -1 |
| `temperature` | 0 takes the most likely token | the model's |
| `top_p`, `min_p`, `top_k` | which tokens may be chosen; `top_k` 0: all | the model's |
| `presence_penalty`, `frequency_penalty` | against words that were used | the model's |
| `repetition_penalty` or `repeat_penalty`, `repeat_last_n` | the same as a factor, over the last tokens | the model's |
| `seed` | where the choice of tokens begins. Whether the same seed always gives the same reply is up to the kernel: drafts and other requests can change what a round chooses | random |
| `stop` | up to 4 texts that end the reply; they are not part of it | none |
| `logprobs`, `top_logprobs` | the probability of every token, and of up to 20 others | `false` |
| `cache_prompt` | `false`: read the whole prompt and keep nothing of it | `true` |
| `cache_salt` | cached text is shared only between requests with the same salt | none |
| `prediction` | text the reply will probably repeat; makes it faster where the model can use it | none |
| `service_tier` | `priority`: others' long prompts may not hold this reply up; `flex`: they may. Without it a stream without tools counts as the first, everything else as the second | |
| `return_progress`, `timings_per_token` | llama.cpp's: events while the prompt is read, times in every event | `false` |

`n` other than 1 and `logit_bias` are refused.

### Thinking

`reasoning_effort` says how much the model thinks; its values are the model's (`/api/models`, `efforts`). The thinking
comes in `reasoning_content` (Messages: a `thinking` block, Responses: a `reasoning` item).

A reply always keeps room for its answer: a quarter of its tokens, at least 512 and at most half. When the thinking
reaches that point the model is told to come to an end. `reasoning_budget_tokens` (or `thinking.budget_tokens`) sets a
smaller limit, 0 none at all. A thinking that repeats one token 256 times is ended too. `--answer-room` and
`--thinking-loop` change both for the whole server.

### Tools

`tools`, `tool_choice` (`auto`, `none`, `required` or a named one) and `parallel_tool_calls` as in each API. A call the
request demands always comes; its arguments are JSON. `"strict": true` in a tool holds its arguments to their schema.
The order of the tools in the request does not matter for the cache. A model that cannot call tools (`/api/models`,
`abilities`) refuses a request with tools.

### Answers in a given form

`response_format` (`text.format` in Responses, `output_config.format` in Messages): `json_object` for any JSON object,
`json_schema` for one that fits a schema. The reply cannot be anything else: tokens that would not fit are never chosen.
It can still be cut off by the length. With `strict` a schema with something that cannot be enforced is refused, with the
place in the message; without it that part is left out.

### Pictures and videos

If the model reads them (`/api/models`, `abilities`): `image_url` and `video_url` parts, Anthropic's `image` blocks,
Responses' `input_image`, also inside the results of tools. As `data:` URLs or by address; the server gets `http` and
`https` addresses itself, but none in the local network unless `--image-fetch-private` is on, and none at all with
`--no-image-fetch`. PNG, JPEG, GIF and BMP are read without help; other pictures and all videos need `ffmpeg` and
`ffprobe` in the path. [server/media](../server/media/README.md) has the limits.

### The reply

One choice with `message.content`, `message.reasoning_content`, `message.tool_calls` and `finish_reason`: `stop`,
`length` or `tool_calls`. As a stream, `chat.completion.chunk` events with the next piece in `delta`, then `[DONE]`.

`usage` counts tokens: `prompt_tokens`, `completion_tokens`, `total_tokens`, `prompt_tokens_details.cached_tokens` for
those taken from the conversation cache, and `completion_tokens_details` for the thinking and a `prediction`. `timings`
has the times and speeds under llama.cpp's names: `cache_n`, `prompt_n`, `prompt_ms`, `prompt_per_second`,
`predicted_n`, `predicted_ms`, `predicted_per_second`, `draft_n`, `draft_n_accepted`. The header `X-Request-Id` names
the request in the monitor.

A client that closes its connection ends its request.

### Texts and tokens

| Route | Takes | Gives |
| --- | --- | --- |
| `POST /v1/completions` | `prompt`: a text or a list of token ids | `choices[0].text` |
| `POST /v1/messages/count_tokens` | a request of `/v1/messages` | `input_tokens` |
| `POST /apply-template` | a request of `/v1/chat/completions`; `add_generation_prompt`: `false` leaves out the beginning of the reply | `prompt`: the text the model would read, and `token_count` |
| `POST /tokenize` | `content`; `parse_special`: `false` reads control tokens as text | `tokens` |
| `POST /detokenize` | `tokens` | `content` |

A text completion has no chat format around it: no thinking, no tools, no pictures. `logprobs` is a number there, how
many alternatives to tell, and the answer has them in the form of chat completions. `echo`, `suffix` and `best_of` are
refused.

## Models

llama.cpp's routes, so tools that manage a llama.cpp server manage this one.

- **`GET /v1/models`** (also `/models`, and `/v1/models/<id>` for one) lists every model of the settings with
  `status.value`: `unloaded`, `loading` or `loaded`. `status.failed` is there after a load that failed.
- **`POST /models/load`** `{"model": "<id>"}` begins to load it and answers at once; the list shows when it is there.
  With `?wait=1` the answer comes when the model is loaded, or says why it is not. Another model is unloaded first.
- **`POST /models/unload`** `{"model": "<id>"}` gives its memory back. A model that answers requests is not unloaded:
  409; `?wait=1` waits for them instead. The next request for it loads it again.
- `POST /models` and `DELETE /models`, llama.cpp's download and removal, are a 501: the settings say what there is.

**`GET /api/models`** says more about each: `kernel` (`name`, `version`, `commit`), `state`, `error`, `context`,
`slots`, `options` (those the settings name, as text), `abilities`, `efforts`, how many requests are `running` and
`waiting`, `loaded_at`, `loading_seconds` (only while it loads), `load_estimate_seconds` and `memory` in bytes.
`default` is the default model's id.

**`GET /api/kernels`** lists the installed kernels with everything a program needs to show their options and to write
them to the settings file: `name`, `version`, `commit`, `gpu` (the maker of the GPUs it runs on, `nvidia`; `null`: it needs none), and `options` with `name` (command line), `key`
(settings file), `title` (for a form; may be empty), `help`, `kind` (`flag`, `integer`, `real`, `text`, `path`,
`choice`), `default` (text; empty when the kernel decides), `choices`,
`changes_output` (replies differ with it) and `section` (the name of the flag it does nothing without; may be empty).
`nibbler --describe` prints the same without a model or a running server.

**`GET /api/memory`** says what the server's process holds now, in bytes: `gpus`, by the maker of the GPU, with `gpu` (of
its memory) and `mapped` (of the system's, mapped for it), and `ram`, the system memory besides. `nibbler --plan` asks a
running server for it, because a loaded model leaves before another one comes.

## Status

These take `?model=<id>`; without it they are about the loaded model, else the default one.

| Route | Tells |
| --- | --- |
| `GET /health` | `status` is `ok` as long as the server can answer or load a model; `loaded`, `loading`, `model`, `max_context`, `version`. 503 only when the loaded model has stopped working |
| `GET /props` | the model's sampling, context, slots, `modalities`, `chat_template_caps` |
| `GET /slots` | one entry for each request that can run at once: how far its prompt is read, how much is written, the speed |
| `GET /metrics` | totals and the last requests' times (JSON), the engine's cache, grammars, pictures |
| `GET /v1/status` | how many requests run and wait |
| `GET /api/monitor`, `?id=` | the last requests; one with its input and output. `POST /api/monitor/clear` empties it |
| `GET /api/agents`, `/api/agents/detail?key=` | the conversations with tools of the last hours, put together from their requests |
| `GET /api/routes?since=` | which experts the last tokens used, for models that have experts |

The monitor holds what users sent and got, in memory only and until the server ends. Whoever may use the server can read
it.
