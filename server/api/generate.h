// generate.h - the generating routes of all APIs, and counting a prompt's tokens. From the request's bytes to a checked
// job: everything that can be wrong with a request is found here, before a model is loaded for it.
#pragma once

#include "server/api/service.h"
#include "server/dialects/translate.h"

namespace nibbler::api {

// POST /v1/chat/completions, /v1/completions, /v1/messages, /v1/responses
void generate(Service&, http::Request&, http::Response&, dialects::Api);

// POST /v1/messages/count_tokens
void count_tokens(Service&, http::Request&, http::Response&);
// POST /apply-template, llama.cpp's: the prompt of a chat request as text
void apply_template(Service&, http::Request&, http::Response&);
// POST /tokenize and /detokenize, llama.cpp's
void tokenize(Service&, http::Request&, http::Response&);
void detokenize(Service&, http::Request&, http::Response&);

}  // namespace nibbler::api
