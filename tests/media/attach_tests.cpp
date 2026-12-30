// attach_tests.cpp - from a chat request to what a kernel takes: pictures that arrived as text in tool results
// (server/media/tool_pictures.h), and the whole of Library::attach (server/media/media.h) with pictures inside the request and
// on a server of the test's own on 127.0.0.1.
#include <algorithm>
#include <atomic>
#include <cmath>

#include "server/media/content_hash.h"
#include "server/media/ffmpeg.h"
#include "server/media/media.h"
#include "server/media/picture.h"
#include "server/media/tool_pictures.h"
#include "tests/media/media_tests.h"
#include "tests/media/support.h"

namespace nibbler::media::test {

namespace {

// What a client's fetch tool makes of a download: head lines, then the body read as UTF-8, which leaves U+FFFD for the bytes
// that are none.
std::string fetched_text(std::string_view url, std::string_view type, std::string_view body) {
    std::string text;
    for (const char c : body) {
        if (static_cast<unsigned char>(c) < 0x80) text += c;
        else text += "\xEF\xBF\xBD";
    }
    return "URL: " + std::string(url) + "\nContent-Type: " + std::string(type) + "\nSize: " + std::to_string(body.size()) +
           " bytes\n\n--- Content ---\n" + text;
}

// The tool message content as the AI SDK's openai-compatible provider sends it: JSON.stringify of
// [{"query": url, "result": text}, ...] (no blanks between the tokens).
std::string sdk_json(const std::vector<std::pair<std::string, std::string>>& results) {
    std::string s = "[";
    for (size_t i = 0; i < results.size(); ++i)
        s += (i ? ",{\"query\":" : "{\"query\":") + json_string(results[i].first) + ",\"result\":" + json_string(results[i].second) + "}";
    return s + "]";
}

std::string head_of(std::string_view url, std::string_view type, size_t size) {
    return "URL: " + std::string(url) + "\nContent-Type: " + std::string(type) + "\nSize: " + std::to_string(size) +
           " bytes\n\n--- Content ---\n";
}

std::string note_ok(std::string_view type, int n) {
    return "[" + std::string(type) + " picture, not text: the server fetched it from the URL above and shows it after "
           "this tool result as image " + std::to_string(n) + "]";
}

}  // namespace

void test_tool_pictures() {
    const Section s{"tool pictures", "the JSON form, plain text, two results, what is left alone, a failed fetch, whole requests"};
    const std::string jpeg_bytes = std::string("\xFF\xD8\xFF\xE0\x00\x10JFIF\x00\x01\x01\x00\x00\x01", 18) + "\x80\x81 abc \xC3\x28 end";
    const PictureCheck check = [](std::string_view url) -> std::string {
        if (url.find("ok") != std::string_view::npos) return {};
        return "the server answered HTTP 404";
    };
    // 1. The AI SDK's JSON form: [{"query","result"}] with \n, \u0000 and raw U+FFFD inside the result's string.
    {
        const std::string url = "https://example.test/ok.jpg";
        const std::string result = fetched_text(url, "image/jpeg", jpeg_bytes);
        const std::string content = sdk_json({{url, result}});
        expect(content.find("\\u0000") != std::string::npos && content.find("\\n") != std::string::npos &&
                   content.find("\xEF\xBF\xBD") != std::string::npos,
               "the content has \\n, \\u0000 and U+FFFD");
        std::string out;
        std::vector<std::string> urls;
        ToolPictures n;
        const bool ok = rewrite_tool_text(content, check, 1, out, urls, n);
        const Json parsed(out);
        const std::string want = head_of(url, "image/jpeg", jpeg_bytes.size()) + note_ok("image/jpeg", 1);
        expect(ok && parsed.ok && parsed.root().is_array() && parsed.root()[0]["result"].as_string() == want &&
                   parsed.root()[0]["query"].as_string() == url,
               "JSON form: the result's body is the note, its head lines kept: %s", out.substr(0, 300).c_str());
        const std::string prefix = "[{\"query\":" + json_string(url) + ",\"result\":\"";
        expect(out.starts_with(prefix) && out.ends_with("\"}]") && content.starts_with(prefix),
               "JSON form: the bytes around the result are as sent");
        expect(urls.size() == 1 && urls[0] == url && n.attached == 1 && n.failed == 0, "JSON form: one picture, its URL");
        std::string again;
        std::vector<std::string> u2;
        ToolPictures n2;
        expect(rewrite_tool_text(content, check, 1, again, u2, n2) && again == out, "JSON form: the same bytes twice");
    }
    // 2. The plain form (the result text itself).
    {
        const std::string url = "http://example.test/ok.png";
        std::string out;
        std::vector<std::string> urls;
        ToolPictures n;
        const bool ok = rewrite_tool_text(fetched_text(url, "image/png", jpeg_bytes), check, 1, out, urls, n);
        expect(ok && out == head_of(url, "image/png", jpeg_bytes.size()) + note_ok("image/png", 1) && urls.size() == 1,
               "plain form: %s", out.c_str());
    }
    // 3. Two results in one message, a picture and an HTML page: the page byte for byte, the picture a note.
    {
        const std::string pic = "https://example.test/ok.png", page = "https://example.test/index.html";
        const std::string html = fetched_text(page, "text/html; charset=utf-8", "<html><body>Hello</body></html>");
        const std::string content = sdk_json({{pic, fetched_text(pic, "image/png", jpeg_bytes)}, {page, html}});
        std::string out;
        std::vector<std::string> urls;
        ToolPictures n;
        const bool ok = rewrite_tool_text(content, check, 1, out, urls, n);
        const Json parsed(out);
        expect(ok && parsed.ok && parsed.root()[1]["result"].as_string() == html &&
                   parsed.root()[0]["result"].as_string() == head_of(pic, "image/png", jpeg_bytes.size()) + note_ok("image/png", 1) &&
                   out.ends_with("," + std::string("{\"query\":") + json_string(page) + ",\"result\":" + json_string(html) + "}]") &&
                   urls.size() == 1,
               "two results: the HTML page as sent, the picture a note: %s", out.substr(0, 400).c_str());
        // the same two as plain text, one after the other: the picture's body ends where the page's head begins
        const std::string plain = fetched_text(pic, "image/png", jpeg_bytes) + "\n\n" + html;
        std::string out2;
        std::vector<std::string> u2;
        ToolPictures n2;
        expect(rewrite_tool_text(plain, check, 1, out2, u2, n2) &&
                   out2 == head_of(pic, "image/png", jpeg_bytes.size()) + note_ok("image/png", 1) + "\n\n" + html,
               "two results as plain text: %s", out2.substr(0, 400).c_str());
    }
    // 4. Left alone: an SVG (text), an ftp URL, a page, no Content-Type line.
    {
        struct Case {
            const char* what;
            std::string text;
        };
        const Case cases[] = {
            {"svg", sdk_json({{"https://example.test/ok.svg", fetched_text("https://example.test/ok.svg", "image/svg+xml", "<svg/>")}})},
            {"svg plain", fetched_text("https://example.test/ok.svg", "image/svg+xml; charset=utf-8", "<svg/>")},
            {"ftp", fetched_text("ftp://example.test/ok.png", "image/png", jpeg_bytes)},
            {"html", sdk_json({{"https://example.test/ok", fetched_text("https://example.test/ok", "text/html", "<p>hi</p>")}})},
            {"no type", "URL: https://example.test/ok.png\nSize: 3 bytes\n\n--- Content ---\nabc"},
            {"text", "Hello, the build passed."},
        };
        for (const Case& c : cases) {
            std::string out = "untouched";
            std::vector<std::string> urls;
            ToolPictures n;
            expect(!rewrite_tool_text(c.text, check, 1, out, urls, n) && out == "untouched" && urls.empty(),
                   "%s left alone", c.what);
        }
    }
    // 5. A picture the server cannot fetch: the body cut, a note with the reason, no image.
    {
        const std::string url = "https://example.test/gone.jpg";
        std::string out;
        std::vector<std::string> urls;
        ToolPictures n;
        const bool ok = rewrite_tool_text(sdk_json({{url, fetched_text(url, "image/jpeg", jpeg_bytes)}}), check, 1, out, urls, n);
        const Json parsed(out);
        expect(ok && urls.empty() && n.failed == 1 &&
                   parsed.root()[0]["result"].as_string() ==
                       head_of(url, "image/jpeg", jpeg_bytes.size()) +
                           "[image/jpeg picture, not text: the server could not fetch it: the server answered HTTP 404]",
               "failed fetch: the note says why: %s", out.c_str());
    }
    // 6. attach_tool_pictures on a whole request: tool messages with string and part contents, numbering per message,
    //    the other messages untouched, `root` itself when nothing changes, the same tree twice.
    {
        const std::string a = "https://example.test/ok-a.jpg", b = "https://example.test/ok-b.png";
        const std::string two = sdk_json({{a, fetched_text(a, "image/jpeg", jpeg_bytes)}, {b, fetched_text(b, "image/png", jpeg_bytes)}});
        const std::string req = R"({"messages": [{"role": "user", "content": "look"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "fetch_web_content", "arguments": "{}"}}, {"id": "c2", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}, {"role": "tool", "tool_call_id": "c1", "content": )" +
                                json_string(two) + R"(}, {"role": "tool", "tool_call_id": "c2", "content": [{"type": "text", "text": )" +
                                json_string(fetched_text(a, "image/jpeg", jpeg_bytes)) + R"(}]}, {"role": "user", "content": "and?"}]})";
        const Json r(req);
        JsonStore st1, st2;
        ToolPictures n, ignored;
        const json::Value out1 = attach_tool_pictures(r.root(), check, st1, n);
        const json::Value out2 = attach_tool_pictures(r.root(), check, st2, ignored);
        const std::string d1 = dump(out1), d2 = dump(out2);
        const Json o(d1);
        const json::Value& m = o["messages"];
        const json::Value& c2 = m[2]["content"];
        const json::Value& c3 = m[3]["content"];
        expect(d1 == d2 && n.attached == 3 && m.size() == 5, "attach: same tree twice, three pictures (%zu)", n.attached);
        expect(c2.size() == 3 && c2[0]["type"].as_string() == "text" && c2[1]["image_url"]["url"].as_string() == a &&
                   c2[2]["image_url"]["url"].as_string() == b && c2[1]["type"].as_string() == "image_url" &&
                   c2[0]["text"].as_string().find(note_ok("image/png", 2)) != std::string_view::npos,
               "attach: string content -> text part, then both pictures in order: %s", dump(c2).substr(0, 300).c_str());
        expect(c3.size() == 2 && c3[0]["text"].as_string() == head_of(a, "image/jpeg", jpeg_bytes.size()) + note_ok("image/jpeg", 1) &&
                   c3[1]["image_url"]["url"].as_string() == a,
               "attach: part content edited in place, numbering starts again per message");
        expect(dump(m[0]) == dump(r["messages"][0]) && dump(m[1]) == dump(r["messages"][1]) && dump(m[4]) == dump(r["messages"][4]) &&
                   m[2]["tool_call_id"].as_string() == "c1",
               "attach: the other messages and members as sent");
        const Json plain(R"({"messages": [{"role": "tool", "content": "URL: https://example.test/ok.png\nContent-Type: text/plain\n\n--- Content ---\nhi"}]})");
        JsonStore st3;
        const json::Value same = attach_tool_pictures(plain.root(), check, st3, ignored);
        expect(same.members().data() == plain.root().members().data() && st3.objects.empty(), "attach: nothing to do -> root itself");
    }
}

namespace {

struct Request {
    std::string text;
    Request& message(std::string_view role, std::string_view content) {   // content: JSON
        text += (text.empty() ? "" : ",") + std::string("{\"role\":\"") + std::string(role) + "\",\"content\":" + std::string(content) + "}";
        return *this;
    }
    std::string json() const { return "{\"model\":\"m\",\"messages\":[" + text + "],\"max_tokens\":8}"; }
};
std::string picture_part(std::string_view url) { return "{\"type\":\"image_url\",\"image_url\":{\"url\":" + json_string(url) + "}}"; }
std::string video_part(std::string_view url) { return "{\"type\":\"video_url\",\"video_url\":{\"url\":" + json_string(url) + "}}"; }
std::string one_picture(std::string_view url) {
    return Request{}.message("user", "[{\"type\":\"text\",\"text\":\"What is this?\"}," + picture_part(url) + "]").json();
}
std::string one_video(std::string_view url) { return Request{}.message("user", "[" + video_part(url) + "]").json(); }

std::string error_of(Library& library, std::string_view request, bool pictures = true, bool videos = true) {
    const Json r(request);
    const auto a = library.attach(r.root(), pictures, videos);
    if (a) return "attached";
    if (a.error().fault != Fault::request) return "another fault: " + a.error().message;
    return a.error().message;
}

std::vector<uint8_t> frame_of(const Media& m, int64_t number = 0) {
    std::vector<uint8_t> out;
    const int64_t numbers[] = {number};
    const auto r = m.read(numbers, [&](std::span<const uint8_t> px) { out.assign(px.begin(), px.end()); });
    expect(r.has_value(), "a frame is read: %s", r ? "" : r.error().message.c_str());
    return out;
}

void order_and_shapes() {
    Library library{Config{.fetch = false}};
    const auto a = bmp(40, 30, 1), b = bmp(8, 60, 2), photo = data_file("photo_120x80.jpg"), turned = data_file("exif_6.jpg");
    const std::string tools = R"("tools":[{"type":"function","function":{"name":"image_url","parameters":{"type":"object"}}}])";
    std::string request =
        Request{}
            .message("system", "\"Be brief.\"")
            .message("user", "[" + picture_part(data_url("image/bmp", a)) + ",{\"type\":\"text\",\"text\":\"and\"}," +
                                 "{\"type\":\"input_image\",\"image_url\":" + json_string(data_url("image/jpeg", photo)) + ",\"detail\":\"auto\"}]")
            .message("assistant", "\"Two.\"")
            .message("tool", "[{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/bmp\",\"data\":\"" + base64(b) + "\"}}]")
            .message("user", picture_part(data_url("image/bmp", a)))   // one part without a list
            .message("user", "[\"a bare text\",{\"type\":\"image\",\"image\":" + json_string(data_url("image/jpeg", turned)) + "}]")
            .json();
    request.insert(1, tools + ",");
    const Json r(request);
    auto got = library.attach(r.root(), true, false);
    if (!expect(got.has_value(), "five pictures in every shape: %s", got ? "" : got.error().message.c_str())) return;
    const std::string want =
        "{" + tools + R"(,"model":"m","messages":[{"role":"system","content":"Be brief."},{"role":"user","content":[)" + picture_part("media:0") +
        R"(,{"type":"text","text":"and"},)" + picture_part("media:1") + R"(]},{"role":"assistant","content":"Two."},{"role":"tool","content":[)" +
        picture_part("media:2") + R"(]},{"role":"user","content":)" + picture_part("media:3") + R"(},{"role":"user","content":["a bare text",)" +
        picture_part("media:4") + R"(]}],"max_tokens":8})";
    expect(got->changed && got->text() == want, "the request names them by their place: %s", got->text().c_str());
    // moving what was attached moves nothing the tree points to
    const Attached moved = std::move(*got);
    expect(moved.text() == want && moved.media.size() == 5 && moved.files.size() == 5, "it can be moved");
    const std::pair<const std::vector<uint8_t>*, std::pair<int, int>> files[] = {{&a, {40, 30}}, {&photo, {120, 80}}, {&b, {8, 60}},
                                                                                {&a, {40, 30}}, {&turned, {16, 24}}};
    for (size_t i = 0; i < moved.media.size(); ++i) {
        const Media& m = *moved.media[i];
        const auto pixels = decode_image(*files[i].first);
        expect(m.kind == MediaKind::picture && m.content == content_hash(*files[i].first) && m.width == files[i].second.first &&
                   m.height == files[i].second.second && m.frames == 1 && m.fps == 0,
               "picture %zu: the hash of its bytes, %dx%d", i, m.width, m.height);
        expect(pixels && frame_of(m) == pixels->rgb, "picture %zu: its pixels", i);
    }
    expect(moved.media[0]->content == moved.media[3]->content && moved.media[0]->content != moved.media[1]->content,
           "equal files, equal hashes");
    const int64_t one[] = {1};
    const auto beyond = moved.media[0]->read(one, [](std::span<const uint8_t>) {});
    expect(!beyond, "a picture has no frame 1");
    const auto s = library.stats();
    expect(s.requests == 1 && s.pictures == 5 && s.videos == 0 && s.known == 1 && !s.fetch, "counted: 5 pictures, one known (%llu)",
           static_cast<unsigned long long>(s.known));
    // the header is right and the rest is not: found when the pixels are asked for
    const auto png = data_file("exact_64x32.png");
    const Json half(one_picture(data_url("image/png", std::span(png).first(png.size() / 2))));
    const auto h = library.attach(half.root(), true, true);
    if (expect(h.has_value(), "half a PNG is attached by its header")) {
        const int64_t zero[] = {0};
        const auto x = h->media[0]->read(zero, [](std::span<const uint8_t>) {});
        expect(!x && x.error().message.starts_with("image 1 of the request: the picture could not be decoded: "), "its pixels fail: %s",
               x ? "read" : x.error().message.c_str());
    }
}

void untouched() {
    Library library{Config{}};
    for (const char* text : {R"({"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":null},{"role":"user","content":[{"type":"text","text":"x"}]}]})",
                             R"({"messages":[]})", R"({"prompt":"x"})", R"({"messages":"no list"})", R"({"messages":[{"role":"user","content":{"type":"text","text":"x"}}]})"}) {
        const Json r(text);
        const auto a = library.attach(r.root(), true, true);
        expect(a && !a->changed && a->media.empty() && a->request.members().data() == r.root().members().data() && a->store.objects.empty() &&
                   a->store.arrays.empty() && a->store.strings.empty() && a->text() == text,
               "nothing is copied without media: %s", text);
    }
    expect(library.stats().requests == 0, "and nothing counted");
}

void refusals() {
    Library plain{Config{.fetch = false}}, fetching{Config{}};
    const std::string inline_only = "send it inline as a data: URL (data:image/png;base64,...) or as a base64 source";
    const std::string all = "send it inline as a data: URL (data:image/png;base64,...), as a base64 source or as an http(s) URL";
    const std::string first = "image 1 of the request: ";
    const auto file = [](std::string_view part) { return Request{}.message("user", "[" + std::string(part) + "]").json(); };
    struct Case {
        std::string request, off, on;   // the sentences without and with fetching; empty: the same, or not asked
    };
    const Case cases[] = {
        {one_picture("https://example.test/cat.png"),
         "remote URLs (http, https) are not fetched by this server (it was started with --no-image-fetch); " + inline_only, ""},
        {one_picture("file:///C:/cat.png"), "local files are not read by this server; " + inline_only,
         "local files are not read by this server; " + all},
        {one_picture("C:\\cat.png"), "local files are not read by this server; " + inline_only, "local files are not read by this server; " + all},
        {one_picture("ftp://host/cat.png"), "only data: URLs and base64 sources are accepted, not 'ftp://host/cat.png'; " + inline_only,
         "only data: URLs, http(s) URLs and base64 sources are accepted, not 'ftp://host/cat.png'; " + all},
        {one_picture("ftp://host/a-picture-with-a-long-name.png"),
         "only data: URLs and base64 sources are accepted, not 'ftp://host/a-picture-wit...'; " + inline_only, ""},
        {file(R"({"type":"input_image","file_id":"file-1"})"), "file ids need stored files, and this server keeps none; " + inline_only,
         "file ids need stored files, and this server keeps none; " + all},
        {file(R"({"type":"image_url","image_url":{}})"), "no picture or video data found in the part; " + inline_only,
         "no picture or video data found in the part; " + all},
        {one_picture("data:image/png;base64,@@@@!!"),
         "the data: URL could not be read: data: URL: base64: character 0x40 at offset 0 is not base64", ""},
        {file(R"({"type":"image","source":{"type":"base64","data":"@"}})"),
         "the base64 data could not be read: base64: character 0x40 at offset 0 is not base64", ""},
        {one_picture("data:,"), "the data is empty", ""},
    };
    for (const Case& c : cases) {
        const std::string off = error_of(plain, c.request);
        expect(off == first + c.off, "refused: %s", off.c_str());
        if (c.on.empty()) continue;
        const std::string on = error_of(fetching, c.request);
        expect(on == first + c.on, "refused, with fetching: %s", on.c_str());
    }
    const std::string unread = error_of(plain, one_picture("data:image/png;base64,AAAAAAAAAAAA"));
    expect(unread.starts_with(first + "the picture could not be read: "), "bytes that are no picture: %s", unread.c_str());
    const std::string good = picture_part(data_url("image/bmp", bmp(8, 8, 1)));
    const std::string second = error_of(plain, Request{}.message("user", "[" + good + "]").message("user", "[" + picture_part("data:,") + "]").json());
    expect(second == "image 2 of the request: the data is empty", "the second picture is named: %s", second.c_str());
    // a model without the ability
    std::string e = error_of(plain, one_picture("data:,"), false, true);
    expect(e == "image 1 of the request: this model does not read pictures", "no pictures: %s", e.c_str());
    e = error_of(plain, one_video("data:,"), true, false);
    expect(e == "video 1 of the request: this model does not read videos", "no videos: %s", e.c_str());
    // a server without ffmpeg
    Config alone{.fetch = false};
    alone.decode.ffmpeg = false;
    Library poor{alone};
    e = error_of(poor, one_video("data:,x"));
    const std::string missing = kWindows ? "ffmpeg.exe and ffprobe.exe are" : "ffmpeg and ffprobe are";
    expect(e == "video 1 of the request: videos are not served: " + missing + " not on this server's PATH", "no ffmpeg: %s", e.c_str());
    e = error_of(poor, one_picture(data_url("image/webp", data_file("lossless_72x56.webp"))));
    expect(e == first + "the picture could not be read: not a JPEG, PNG, BMP or GIF picture", "a WebP without ffmpeg: %s", e.c_str());
    if (!ffmpeg_available()) return;
    e = error_of(plain, one_video("data:video/mp4;base64,AAAAAAAA"));
    expect(e.starts_with("video 1 of the request: the video could not be read: no video stream found"), "bytes that are no video: %s", e.c_str());
}

void videos() {
    if (!ffmpeg_available()) return;
    Library library{Config{.fetch = false}};
    const auto clip = data_file("clip_160x120.mp4");
    const Json r(Request{}
                     .message("user", "[" + picture_part(data_url("image/bmp", bmp(8, 8, 1))) + "," + video_part(data_url("video/mp4", clip)) + "]")
                     .message("user", "[{\"type\":\"input_video\",\"video_url\":" + json_string(data_url("video/mp4", clip)) + "}]")
                     .json());
    std::vector<uint8_t> frame17;
    {
        const auto a = library.attach(r.root(), true, true);
        if (!expect(a.has_value() && a->media.size() == 3, "a picture and two videos: %s", a ? "" : a.error().message.c_str())) return;
        expect(a->text() == Request{}
                                .message("user", "[" + picture_part("media:0") + "," + video_part("media:1") + "]")
                                .message("user", "[" + video_part("media:2") + "]")
                                .json(),
               "one count over both kinds: %s", a->text().c_str());
        const Media& v = *a->media[1];
        expect(v.kind == MediaKind::video && v.width == 160 && v.height == 120 && v.frames == 30 && v.fps == 10.0 &&
                   v.content == content_hash(clip) && a->media[2]->content == v.content && a->media[2]->frames == 30,
               "the video: 160x120, 30 frames, 10 a second");
        expect(files_in_temp() == 1, "the second copy was known: only the first went to ffprobe");
        frame17 = frame_of(v, 17);
        std::vector<std::vector<uint8_t>> frames(4);
        std::vector<std::thread> threads;
        for (size_t t = 0; t < frames.size(); ++t)
            threads.emplace_back([&, t] {
                const int64_t numbers[] = {17};
                (void)a->media[1 + t % 2]->read(numbers, [&](std::span<const uint8_t> px) { frames[t].assign(px.begin(), px.end()); });
            });
        for (std::thread& t : threads) t.join();
        expect(frame17.size() == 160 * 120 * 3 && std::all_of(frames.begin(), frames.end(), [&](const auto& f) { return f == frame17; }),
               "frame 17 from four threads and both copies");
        expect(files_in_temp() == 2, "a file for each of the two while they live (%zu)", files_in_temp());
        const int64_t back[] = {3, 1};
        const auto x = v.read(back, [](std::span<const uint8_t>) {});
        expect(!x && x.error().message.starts_with("video 1 of the request: the video could not be decoded: "), "an error names the video: %s",
               x ? "read" : x.error().message.c_str());
    }
    expect(files_in_temp() == 0, "both files are gone with the request");
    const auto again = library.attach(r.root(), true, true);
    expect(again && files_in_temp() == 0 && again->media[1]->frames == 30 && again->media[1]->fps == 10.0, "sent again: no ffprobe run");
    expect(again && frame_of(*again->media[1], 17) == frame17, "sent again: the same frame");
    expect(library.stats().videos == 4 && library.stats().known == 4, "counted: 4 videos and 2 pictures, 4 of them known");
}

void fetched() {
    const auto photo = data_file("photo_120x80.jpg"), png = data_file("exact_64x32.png");
    FileServer server;
    server.add("/photo.jpg", "image/jpeg", photo);
    server.add("/pic.png", "image/png", png);
    server.add("/not-a-picture.png", "image/png", bytes_of("hello, I am text"));
    if (!expect(server.start(), "the picture server starts")) return;
    Config config{.fetch_private = true};
    config.log = [](std::string_view) {};
    Library library{config};
    {
        const Json r(one_picture(" " + server.url("/photo.jpg") + "\n"));
        for (int i = 0; i < 2; ++i) {
            const auto a = library.attach(r.root(), true, true);
            expect(a && a->media.size() == 1 && a->media[0]->content == content_hash(photo) && a->media[0]->width == 120 &&
                       a->text() == one_picture("media:0"),
                   "a picture by its URL, time %d: %s", i + 1, a ? a->text().c_str() : a.error().message.c_str());
        }
        expect(server.count("/photo.jpg") == 1, "downloaded once (%d)", server.count("/photo.jpg"));
    }
    std::string e = error_of(library, one_picture(server.url("/missing.png")));
    expect(e == "image 1 of the request: the URL could not be fetched: the server answered HTTP 404", "404: %s", e.c_str());
    e = error_of(library, one_picture(server.url("/not-a-picture.png")));
    expect(e.starts_with("image 1 of the request: the picture could not be read: "), "text: %s", e.c_str());

    // tool results: a picture, one that is gone, one that is none, a page
    const std::string photo_url = server.url("/photo.jpg"), pic_url = server.url("/pic.png"), gone = server.url("/gone.png"),
                      none = server.url("/not-a-picture.png");
    const auto result = [&](const std::string& url) { return std::pair{url, fetched_text(url, "image/png", "\x89PNG\xFF")}; };
    const std::string page = fetched_text(server.url("/a"), "text/html", "<p>hi</p>");
    const std::string tool_text = sdk_json({result(photo_url), result(gone), result(none), {server.url("/a"), page}});
    const std::string request = Request{}
                                    .message("user", "[" + picture_part(data_url("image/png", png)) + "]")
                                    .message("tool", json_string(tool_text))
                                    .message("tool", "[{\"type\":\"text\",\"text\":" + json_string(fetched_text(pic_url, "image/png", "\x89PNG")) +
                                                         "}," + picture_part(data_url("image/png", png)) + "]")
                                    .json();
    const Json r(request);
    const auto a = library.attach(r.root(), true, true);
    if (expect(a.has_value(), "tool results with pictures: %s", a ? "" : a.error().message.c_str())) {
        const Json got(a->text());
        const json::Value& m = got["messages"];
        const std::string_view note = m[1]["content"][0]["text"].as_string();
        const Json notes(note);
        expect(a->media.size() == 4 && m[0]["content"][0]["image_url"]["url"].as_string() == "media:0" && m[1]["content"].size() == 2 &&
                   m[1]["content"][1]["image_url"]["url"].as_string() == "media:1" && m[2]["content"].size() == 3 &&
                   m[2]["content"][1]["image_url"]["url"].as_string() == "media:2" &&
                   m[2]["content"][2]["image_url"]["url"].as_string() == "media:3",
               "each follows its message's parts, counted in order: %s", a->text().c_str());
        expect(a->media[1]->content == content_hash(photo) && a->media[3]->content == content_hash(png) && a->media[1]->width == 120,
               "and is the picture at the URL");
        expect(notes.root()[0]["result"].as_string().ends_with("\n[image/png picture, not text: the server fetched it from the URL above and "
                                                               "shows it after this tool result as image 1]") &&
                   notes.root()[1]["result"].as_string().ends_with("\n[image/png picture, not text: the server could not fetch it: the server "
                                                                   "answered HTTP 404]") &&
                   notes.root()[2]["result"].as_string().find("the server could not fetch it: the answer is not a picture this server reads (") !=
                       std::string_view::npos &&
                   notes.root()[3]["result"].as_string() == page,
               "the notes say what happened: %s", std::string(note).c_str());
        const auto again = library.attach(r.root(), true, true);
        expect(again && again->text() == a->text() && server.count("/pic.png") == 1 && server.count("/gone.png") == 1,
               "sent again: the same request to the byte, no download (%d, %d): %s", server.count("/pic.png"), server.count("/gone.png"),
               again ? again->text().c_str() : again.error().message.c_str());
    }
    const auto s = library.stats();
    expect(s.fetch && s.tool_pictures == 4 && s.tool_picture_failures == 4 && s.fetched.downloads == 5 && s.fetched.failures == 2 &&
               s.fetched.entries == 3 && s.attach_ms > 0,
           "counted: %llu tool pictures, %llu not shown, %llu downloads", static_cast<unsigned long long>(s.tool_pictures),
           static_cast<unsigned long long>(s.tool_picture_failures), static_cast<unsigned long long>(s.fetched.downloads));
    // a cache without room: the picture that was checked is not downloaded again for its part
    {
        Config tiny = config;
        tiny.limits.cache_bytes = 100;
        Library l{tiny};
        const int before = server.count("/photo.jpg");
        const Json one(Request{}.message("tool", json_string(fetched_text(photo_url, "image/jpeg", "\xFF"))).json());
        const auto x = l.attach(one.root(), true, true);
        expect(x && x->media.size() == 1 && server.count("/photo.jpg") == before + 1, "one download without a cache (%d)",
               server.count("/photo.jpg") - before);
    }
    // tool results stay as they are for a model without pictures, and without fetching
    const Json tool(Request{}.message("tool", json_string(tool_text)).json());
    const int before = server.total();
    Library off{Config{.fetch = false}};
    const auto blind = library.attach(tool.root(), false, false), quiet = off.attach(tool.root(), true, true);
    expect(blind && !blind->changed && quiet && !quiet->changed && server.total() == before && quiet->text() == tool.text,
           "tool results stay without pictures, and without fetching");
    // the address rule: 127.0.0.1 is not public
    Config guarded{};
    guarded.log = [](std::string_view) {};
    Library strict{guarded};
    const std::string rule = "127.0.0.1 is not a public address; --image-fetch-private allows it";
    e = error_of(strict, one_picture(photo_url));
    expect(e == "image 1 of the request: the URL could not be fetched: " + rule, "a private address: %s", e.c_str());
    const auto t = strict.attach(tool.root(), true, true);
    expect(t && t->media.empty() && t->changed && t->text().find("the server could not fetch it: " + rule) != std::string::npos &&
               server.total() == before,
           "a tool result's picture there gets a note, and nothing is asked: %s", t ? t->text().c_str() : t.error().message.c_str());
}

}  // namespace

void test_attach() {
    const Section s{"attach", std::string("every part shape in order, refusals, abilities, ") +
                                  (ffmpeg_available() ? "videos" : "videos skipped") + ", URLs and tool results from a server on 127.0.0.1"};
    untouched();
    order_and_shapes();
    refusals();
    videos();
    fetched();
}

}  // namespace nibbler::media::test
