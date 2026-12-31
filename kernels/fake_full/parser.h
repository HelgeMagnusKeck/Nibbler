// parser.h - reads the full fake model's replies: thinking, text and tool calls.
#pragma once

#include <deque>
#include <string>
#include <vector>

#include "front.h"
#include "sdk/text/utf8.h"

namespace fake_full {

class FullParser final : public nibbler::Parser {
public:
    FullParser(const FullFront& front, const FullPrompt& prompt);
    bool push(int32_t id, std::vector<nibbler::Event>& events) override;
    void finish(std::vector<nibbler::Event>& events) override;
    bool thinking() const override { return place_ == Place::thinking; }

private:
    enum class Place { thinking, text, name, arguments };
    bool step(int32_t id, std::vector<nibbler::Event>& events);
    void take_opening(std::vector<nibbler::Event>& events);
    void text(std::string_view bytes, std::vector<nibbler::Event>& events);
    void drain(std::vector<nibbler::Event>& events);
    void break_off(std::vector<nibbler::Event>& events);
    bool start_call(std::vector<nibbler::Event>& events);
    void end_call(bool complete, std::vector<nibbler::Event>& events);
    std::string_view hold(std::string text) { return held_.emplace_back(std::move(text)); }

    const FullFront& front_;
    const bool may_think_;             // the model may open a thinking itself
    Place place_;
    std::vector<int32_t> opening_;     // of a call the prompt has opened, until the first token of the reply
    nibbler::text::Utf8Stream stream_;
    std::string name_, arguments_, raw_;
    uint32_t calls_ = 0;
    std::deque<std::string> held_;     // what the events of the last call point to
};

}  // namespace fake_full
