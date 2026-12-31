// render.h - from a chat request to the model's prompt: the tools in a stable order, the pictures fetched, the kernel's
// front asked. Shared by the generating routes and those that only count or show a prompt.
#pragma once

#include <memory>
#include <string>
#include <string_view>

#include "server/api/problem.h"
#include "server/api/service.h"

namespace nibbler::api {

struct Rendered {
    media::Attached attached;            // the pictures and videos; the prompt points to them, so it goes first
    std::unique_ptr<Prompt> prompt;
};

// `request`: a chat request; `text`: the same as JSON text, used when nothing in it changes. `options.media` is set
// here. `need`: what the model can do, with its settings.
Checked<Rendered> render(Service&, const Front&, const Need& need, const json::Value& request, std::string_view text,
                         RenderOptions options);

}  // namespace nibbler::api
