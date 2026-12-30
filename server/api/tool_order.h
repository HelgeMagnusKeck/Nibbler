// tool_order.h - keeps the order of the tools stable between requests. A prompt has the tools before the conversation,
// so a client that sends the same tools in another order would make the model read the whole prompt again. The server
// remembers the last orders of tool names, of all clients together and in memory only, and puts a request's tools into
// the one that shares the most names with it, if that is at least half of them. Tools the order does not have follow as
// sent. A single tool, or tools of which two have the same name, stay as sent.
#pragma once

#include <cstddef>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace nibbler::api {

class ToolOrder {
public:
    // The order to render the tools in, as indices into `names`, the names in the order sent. Remembers the result as
    // the latest order. Any thread.
    std::vector<size_t> arrange(const std::vector<std::string_view>& names);

    static constexpr size_t kRemembered = 64;

private:
    std::mutex mu_;
    std::deque<std::vector<std::string>> orders_;   // the latest last
};

}  // namespace nibbler::api
