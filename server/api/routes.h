// routes.h - which path does what, and who may ask for it. docs/http-api.md describes every route for clients.
#pragma once

#include "server/api/guard.h"
#include "server/api/service.h"

namespace nibbler::api {

// Answers a request: the one handler of the HTTP server. Any thread.
void answer_request(Service&, const Guard&, http::Request&, http::Response&);

}  // namespace nibbler::api
