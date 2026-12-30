// writers.h - internal to server/dialects: the writers behind make_writer(), and how an event is put on the wire.
#pragma once

#include <memory>
#include <string>
#include <string_view>

#include "sdk/json/builder.h"
#include "server/dialects/writer.h"

namespace nibbler::dialects {

std::unique_ptr<Writer> make_chat_writer(const Form& form);
std::unique_ptr<Writer> make_completion_writer(const Form& form);
std::unique_ptr<Writer> make_messages_writer(const Form& form);
std::unique_ptr<Writer> make_responses_writer(const Form& form);

// Something every client skips and that keeps the connection busy.
inline constexpr std::string_view kKeepalive = ": keep-alive\n\n";

// Appends an event that carries its name also as the member "type"; `members` writes the others.
template <class F>
void typed_event(std::string& out, std::string_view type, F&& members) {
    out += "event: ";
    out += type;
    out += "\ndata: ";
    json::Builder j(out);
    j.begin_object().member("type", type);
    members(j);
    j.end_object();
    out += "\n\n";
}

}  // namespace nibbler::dialects
