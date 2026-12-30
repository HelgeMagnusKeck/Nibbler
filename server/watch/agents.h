// agents.h - the agents view: the monitor's records grouped into conversations, one row per agent, and the details of
// one (task, thinking, answer, tool calls). The dashboard shows them.
//
// Grouping: the requests with the same system prompt and first user message are one conversation. One whose first user
// message starts with a summary ("Context summary:", ...) continues the latest conversation with the same system
// prompt. A request without tools that asks for a summary or a title (system prompt or task mention "summar" or
// "title") joins the conversation nearest in time and never gives it its title or task; it is a row of its own, of the
// kind title or summary, only when it stands alone. Which model answered makes no difference.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "server/watch/monitor.h"

namespace nibbler::watch {

struct AgentRow {
    std::string key;          // names the conversation as long as the monitor has it
    std::string title;        // the first user message, shortened to one line
    std::string state;        // waiting, reading, thinking, writing, calling, tool, done, error
    std::string kind;         // main, subagent, title, summary
    std::string model;        // the id of the model that answers its latest request; empty: none was chosen
    int32_t requests = 0;
    int32_t tools = 0;        // tool calls so far
    int32_t ctx_tokens = 0;   // prompt and output of its latest request
    int32_t slot = -1;        // of its running request; -1: none
    double started_at = 0;    // its first request, seconds since 1970
    double last_at = 0;       // its latest activity
    bool active = false;      // a request runs
};

struct DetailLine {
    enum Kind : uint8_t { text, thinking, answer, call, info } kind = text;
    std::string s;
};

// The conversations with a request in the last `window_s` seconds before `now_s`, at most `max_rows`. The working ones
// come first, by when they began, so that rows do not swap while several write; then the rest by when they ended. Any
// thread; takes the monitor's locks briefly.
std::vector<AgentRow> list_agents(const Monitor&, double now_s, double window_s = 3 * 3600, size_t max_rows = 64);

// One conversation: its task, and the thinking, answer and tool calls of its latest request. Lines of kind info head
// the parts. Wrapped to `width` columns, of which a wide character takes two; 0 or less: one line per line of the
// text. Control characters and marks that turn the writing direction are shown as '?'. Empty for an unknown key. Any
// thread.
std::vector<DetailLine> agent_details(const Monitor&, std::string_view key, int width);

// GET /api/agents: {"now", "agents": [the rows of list_agents]}, at most 1,000.
std::string agents_json(const Monitor&, double now_s, double window_s);
// GET /api/agents/detail?key=: appends {"key", "lines": [{"kind", "s"}]}, not wrapped. False for an unknown key.
bool agent_json(const Monitor&, std::string_view key, std::string& out);

}  // namespace nibbler::watch
