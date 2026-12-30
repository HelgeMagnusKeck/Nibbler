// parser.cpp - the reader of replies (parser.h).
#include "parser.h"

namespace fake_full {

using namespace nibbler;

FullParser::FullParser(const FullFront& front, const FullPrompt& prompt)
    : front_(front), may_think_(prompt.may_think), place_(prompt.thinking ? Place::thinking : Place::text) {
    if (prompt.opened) opening_ = prompt.opening;
}

bool FullParser::push(int32_t id, std::vector<Event>& events) {
    held_.clear();
    take_opening(events);
    return step(id, events);
}

void FullParser::finish(std::vector<Event>& events) {
    held_.clear();
    take_opening(events);
    drain(events);
    break_off(events);
}

// The reply's first call began in the prompt. Its events come with the reply's first token.
void FullParser::take_opening(std::vector<Event>& events) {
    for (const int32_t id : opening_) step(id, events);
    opening_.clear();
}

bool FullParser::step(int32_t id, std::vector<Event>& events) {
    const bool in_call = place_ == Place::name || place_ == Place::arguments;
    if (front_.special(id)) drain(events);
    if (id == kEnd || id == kStop) {
        break_off(events);
        return true;
    }
    if (may_think_ && place_ == Place::text && id == kThink) {
        place_ = Place::thinking;
        return false;
    }
    if (place_ == Place::thinking && id == kEndThink) {
        place_ = Place::text;
        return false;
    }
    // A call the model only thinks about is thinking: there kCall is text like any other token.
    if (place_ != Place::thinking && id == kCall) {
        break_off(events);
        place_ = Place::name;
        name_.clear(), arguments_.clear();
        raw_ = front_.token_bytes(id);
        return false;
    }
    if (in_call) raw_ += front_.token_bytes(id);
    if (place_ == Place::name && id == kArgs) {
        start_call(events);
    } else if (in_call && id == kEndCall) {
        if (place_ == Place::arguments || start_call(events)) end_call(true, events);
    } else {
        text(front_.token_bytes(id), events);
    }
    return false;
}

// Bytes for the place the reply is in. A token may end inside a character: the stream holds such bytes back.
void FullParser::text(std::string_view bytes, std::vector<Event>& events) {
    std::string s;
    stream_.push(bytes, s);
    if (s.empty()) return;
    switch (place_) {
    case Place::thinking: events.push_back({EventKind::reasoning, hold(std::move(s))}); break;
    case Place::text: events.push_back({EventKind::content, hold(std::move(s))}); break;
    case Place::name: name_ += s; break;
    case Place::arguments:
        arguments_ += s;
        events.push_back({EventKind::tool_args, hold(std::move(s)), {}, {}, calls_});
        break;
    }
}

// No byte is held back any longer: a control token or the end follows.
void FullParser::drain(std::vector<Event>& events) {
    std::string rest;
    stream_.finish(rest);
    text(rest, events);
}

// A call that is still open will not be completed. Without its whole name it is none, and what there is of it is text.
void FullParser::break_off(std::vector<Event>& events) {
    if (place_ == Place::arguments) end_call(false, events);
    if (place_ != Place::name) return;
    place_ = Place::text;
    events.push_back({EventKind::content, hold(raw_)});
}

// The name is over. False: it is empty, and this is no call.
bool FullParser::start_call(std::vector<Event>& events) {
    constexpr std::string_view kLabel = "name=";
    if (name_.starts_with(kLabel)) name_.erase(0, kLabel.size());
    if (name_.empty()) {
        break_off(events);
        return false;
    }
    place_ = Place::arguments;
    events.push_back({EventKind::tool_start, {}, hold(name_), {}, calls_});
    return true;
}

void FullParser::end_call(bool complete, std::vector<Event>& events) {
    if (complete && arguments_.empty()) text("{}", events);
    events.push_back({EventKind::tool_end, hold(arguments_), hold(name_), hold(raw_), calls_++, complete});
    place_ = Place::text;
}

}  // namespace fake_full
