// models.h - the list of models, and loading and unloading them: OpenAI's /v1/models and the routes of llama.cpp's
// server with several models, which other tools know.
#pragma once

#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "server/api/service.h"

namespace nibbler::api {

// GET /v1/models and /models; with `id` one entry (GET /v1/models/<id>).
void list_models(Service&, http::Response&, std::string_view id = {});
// GET /api/models: everything the server knows about its models, for its own dashboard and app.
void describe_models(Service&, http::Response&);
// GET /api/memory: what this process holds of the computer's memory.
void describe_memory(Service&, http::Response&);
// The same, from the server that runs where `settings` say: nothing if none does, or if it does not answer.
models::Holding held_by_running_server(const Settings& settings);
// GET /api/kernels: the installed kernels with the options each of them has, for a program that shows or sets them.
void describe_kernels(Service&, http::Response&);
// The same text, for --describe.
std::string kernels_json(std::span<const std::shared_ptr<const models::KernelFile>>);
// POST /models/load and /models/unload, both with {"model": "<id>"}. They answer at once; with ?wait=1 when it is done.
void load_model(Service&, http::Request&, http::Response&);
void unload_model(Service&, http::Request&, http::Response&);

}  // namespace nibbler::api
