// status.h - the routes that tell how the server is and what it does. All answer without waiting for the GPU. Those
// about a model take `?model=<id>`; without it they are about the loaded one, else the default.
#pragma once

#include "server/api/service.h"

namespace nibbler::api {

void health(Service&, http::Request&, http::Response&);         // GET /health
void props(Service&, http::Request&, http::Response&);          // GET /props, llama.cpp's
void slots(Service&, http::Request&, http::Response&);          // GET /slots, llama.cpp's with more in it
void status(Service&, http::Request&, http::Response&);         // GET /v1/status: is it idle, did others use it
void metrics(Service&, http::Request&, http::Response&);        // GET /metrics
void monitor(Service&, http::Request&, http::Response&);        // GET /api/monitor[?id=]
void clear_monitor(Service&, http::Request&, http::Response&);  // POST /api/monitor/clear
void agents(Service&, http::Request&, http::Response&);         // GET /api/agents[?window=<seconds>]
void agent(Service&, http::Request&, http::Response&);          // GET /api/agents/detail?key=
void routes(Service&, http::Request&, http::Response&);         // GET /api/routes?since=: the experts view

}  // namespace nibbler::api
