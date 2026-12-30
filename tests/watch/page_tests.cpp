// page_tests.cpp - the dashboard page as it is compiled in: it is whole, asks only this server, knows every state the
// server reports, and has a single place that writes HTML, which escapes everything it is given.
#include "server/dashboard/dashboard.h"
#include "tests/watch/check.h"

namespace nibbler::watch::test {

namespace {

size_t count(std::string_view text, std::string_view what) {
    size_t n = 0;
    for (size_t at = text.find(what); at != text.npos; at = text.find(what, at + what.size())) ++n;
    return n;
}

}  // namespace

void page_tests() {
    const std::string_view page = dashboard_page();
    const auto has = [&](std::string_view text) { return page.find(text) != page.npos; };
    expect(page.starts_with("<!DOCTYPE html>") && page.ends_with("</html>\n") && page.find('\0') == page.npos &&
               has("id=\"nibbler-dashboard\""),
           "the whole page is there (%zu bytes)", page.size());

    for (const std::string_view route : {"\"/health\"", "\"/props\"", "\"/metrics\"", "\"/slots\"", "\"/api/models\"",
                                         "\"/api/agents?window=\"", "\"/api/agents/detail?key=\"", "\"/api/routes?since=\"",
                                         "\"/models/\" + act"})
        expect(has(route), "the page asks for %s", std::string(route).c_str());
    for (const std::string_view state : {"waiting", "reading", "thinking", "writing", "calling", "tool", "done", "error",
                                         "unloaded", "loading", "loaded", "failed"})
        expect(has("    " + std::string(state) + ": { color: \"--"), "the page knows the state %s", std::string(state).c_str());

    // The only address in it is the name of the SVG format, and nothing is loaded from a file of its own.
    expect(count(page, "http://") + count(page, "https://") == count(page, "http://www.w3.org/2000/svg"),
           "the page names no other site");
    for (const std::string_view tag : {"<script src", "<link rel=\"stylesheet", "@import", "@font-face", "url(", "<img", "import("})
        expect(!has(tag), "the page loads nothing with %s", std::string(tag).c_str());
    expect(count(page, "<link") == 1 && has("<link rel=\"icon\" type=\"image/svg+xml\" href=\"data:"), "its icon is inside");
    expect(kDashboardPolicy.find("default-src 'none'") != kDashboardPolicy.npos &&
               kDashboardPolicy.find("connect-src 'self'") != kDashboardPolicy.npos,
           "the policy allows this server only");

    // Texts of clients and models: html`...` escapes every value, setHtml() takes nothing else, and no other code
    // makes HTML or code of a text.
    expect(count(page, "innerHTML") == 1 && has("if (!(h instanceof Html)) throw") && has("el.innerHTML = h.text;"),
           "one place writes HTML (%zu)", count(page, "innerHTML"));
    expect(count(page, "new Html(") == 1, "one place makes it");
    expect(has("const ESC = { \"&\": \"&amp;\", \"<\": \"&lt;\", \">\": \"&gt;\", '\"': \"&quot;\", \"'\": \"&#39;\" };") &&
               has(".replace(/[&<>\"']/g, (c) => ESC[c])"),
           "the five characters that mean something in HTML are escaped");
    for (const std::string_view way : {"outerHTML", "insertAdjacentHTML", "document.write", "createContextualFragment",
                                       "DOMParser", "eval(", "new Function", "srcdoc", "javascript:"})
        expect(!has(way), "the page does not use %s", std::string(way).c_str());
    expect(count(page, "=${") == 0, "an attribute's value stands in quotes");
    expect(!has(" onclick=") && !has(" onerror=") && !has(" onload="), "no script in attributes");
    std::printf("page: %zu bytes\n", page.size());
}

}  // namespace nibbler::watch::test
