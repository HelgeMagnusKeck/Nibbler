// inline_tests.cpp - what needs no picture decoder: base64 and data: URLs, eliding, the shapes of a media part, the content
// hash.
#include <algorithm>
#include <bit>
#include <random>
#include <set>

#include "server/media/content_hash.h"
#include "server/media/inline.h"
#include "server/media/parts.h"
#include "tests/media/media_tests.h"
#include "tests/media/support.h"

namespace nibbler::media::test {

namespace {

void base64_and_urls() {
    const std::pair<const char*, const char*> good[] = {
        {"", ""},          {"Zg==", "f"},          {"Zg", "f"},           {"Zm8=", "fo"},
        {"Zm8", "fo"},     {"Zm9v", "foo"},        {"Zm9vYg==", "foob"},  {"Zm9vYmE=", "fooba"},
        {"Zm9vYmFy", "foobar"}, {"Zm9v\r\nYm Fy\t", "foobar"}};
    for (const auto& [in, want] : good) {
        const auto r = decode_base64(in);
        expect(r && *r == bytes_of(want), "base64 '%s'", in);
    }
    for (const char* bad : {"Zm9v!", "Z", "Zg=", "Zg===", "Zg==Zg==", "Zm9vY", "Zm=9v"})
        expect(!decode_base64(bad), "base64 '%s' is refused", bad);
    const auto u = decode_base64("-_8=");
    expect(u && *u == std::vector<uint8_t>{0xFB, 0xFF}, "URL-safe base64");
    std::mt19937 rng(7);
    for (int i = 0; i < 300; ++i) {
        std::vector<uint8_t> b(rng() % 400);
        for (auto& v : b) v = static_cast<uint8_t>(rng());
        const auto r = decode_base64(base64(b));
        expect(r && *r == b, "base64 round trip of %zu bytes", b.size());
    }
    auto d = parse_data_url("data:image/png;base64,iVBORw0KGgo=");
    expect(d && d->mime == "image/png" && d->bytes == std::vector<uint8_t>{0x89, 'P', 'N', 'G', 13, 10, 26, 10},
           "data: URL of a PNG's first bytes");
    d = parse_data_url("DATA:Image/JPEG;name=a.jpg;BASE64,/9j/");
    expect(d && d->mime == "image/jpeg" && d->bytes == std::vector<uint8_t>{0xFF, 0xD8, 0xFF},
           "data: URL with parameters, in upper case");
    d = parse_data_url("data:,Hello%2C%20World%21");
    expect(d && d->mime.empty() && d->bytes == bytes_of("Hello, World!"), "data: URL, percent-encoded");
    d = parse_data_url("data:text/plain;charset=utf-8,%E2%82%ac%");
    expect(d && d->bytes == std::vector<uint8_t>{0xE2, 0x82, 0xAC, '%'}, "data: URL, percent-encoded bytes and a lone %%");
    for (const char* bad : {"http://x/y.png", "data:image/png;base64", "data:image/png;base64,@@@@", "dat"})
        expect(!parse_data_url(bad), "data: URL '%s' is refused", bad);
    const auto png = data_file("exact_64x32.png");
    const auto whole = parse_data_url(data_url("image/png", png));
    expect(whole && whole->bytes == png, "a PNG through a data: URL");
}

void eliding() {
    const std::string big(600, 'A'), small(100, 'A');
    const std::string request =
        R"({"messages":[{"role":"user","content":[{"type":"text","text":"What is this?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,)" +
        big + R"("}},{"type":"image","source":{"type":"base64","media_type":"image/png","data":")" + big +
        R"("}},{"type":"image_url","image_url":{"url":"data:image/png;base64,)" + small + R"("}},{"type":"text","text":")" + big +
        R"("},{"type":"image_url","image_url":{"url":"DATA:)" + big + R"("}}]}],"n":1})";
    const Json r(request);
    JsonStore store;
    const std::string got = dump(elide_media(r.root(), store));
    const std::string want =
        R"j({"messages":[{"role":"user","content":[{"type":"text","text":"What is this?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,... (622 characters)"}},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"(600 characters of base64)"}},{"type":"image_url","image_url":{"url":"data:image/png;base64,)j" +
        small + R"j("}},{"type":"text","text":")j" + big + R"j("},{"type":"image_url","image_url":{"url":"DATA:... (605 characters)"}}]}],"n":1})j";
    expect(r.ok && got == want, "long data: URLs and base64 sources become notes, the rest stays: %s", got.c_str());
    const Json plain(R"({"messages":[{"role":"user","content":"hi"}]})");
    JsonStore untouched;
    const json::Value same = elide_media(plain.root(), untouched);
    expect(same.members().data() == plain.root().members().data() && untouched.objects.empty(), "nothing to elide: the tree itself");
}

void shapes() {
    using S = SourceKind;
    struct Case {
        const char* part;
        S kind;
        const char* text;
    };
    const Case table[] = {
        {R"({"type":"image_url","image_url":{"url":"data:,x"}})", S::kDataUrl, "data:,x"},
        {R"({"type":"image_url","image_url":" DATA:,x\n"})", S::kDataUrl, "DATA:,x"},
        {R"({"type":"input_image","image_url":"https://a.test/x.png","detail":"auto"})", S::kRemote, "https://a.test/x.png"},
        {R"({"type":"image","image":"HTTP://a.test/x"})", S::kRemote, "HTTP://a.test/x"},
        {R"({"type":"image","url":"http://a.test/x"})", S::kRemote, "http://a.test/x"},
        {R"({"type":"video","video":{"url":"data:,v"}})", S::kDataUrl, "data:,v"},
        {R"({"type":"input_video","video_url":"data:,v"})", S::kDataUrl, "data:,v"},
        {R"({"type":"input_video","input_video":{"url":"data:,v"}})", S::kDataUrl, "data:,v"},
        {R"({"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}})", S::kBase64, "AAAA"},
        {R"({"type":"image","source":{"type":"url","url":"http://a.test/y"}})", S::kRemote, "http://a.test/y"},
        {R"({"type":"image","source":{"type":"file","file_id":"f"}})", S::kFileId, ""},
        {R"({"type":"image","image":{"source":{"type":"base64","data":"BBBB"}}})", S::kBase64, "BBBB"},
        {R"({"type":"input_image","file_id":"file-1"})", S::kFileId, ""},
        {R"({"type":"image_url","image_url":"file:///C:/a.png"})", S::kLocal, "file:///C:/a.png"},
        {R"({"type":"image_url","image_url":"C:\\a.png"})", S::kLocal, "C:\\a.png"},
        {R"({"type":"image_url","image_url":"/etc/a.png"})", S::kLocal, "/etc/a.png"},
        {R"({"type":"image_url","image_url":"\\\\host\\a.png"})", S::kLocal, "\\\\host\\a.png"},
        {R"({"type":"image_url","image_url":"./a.png"})", S::kLocal, "./a.png"},
        {R"({"type":"image_url","image_url":"ftp://a.test/x"})", S::kOther, "ftp://a.test/x"},
        {R"({"type":"image_url","image_url":{}})", S::kNone, ""},
        {R"({"type":"image_url"})", S::kNone, ""},
    };
    for (const Case& c : table) {
        const Json part(c.part);
        const Source s = find_source(part.root());
        expect(part.ok && media_kind(part.root()) && s.kind == c.kind && s.text == c.text, "the source of %s: kind %d, '%s'", c.part,
               static_cast<int>(s.kind), std::string(s.text).c_str());
    }
    for (const char* type : {"image_url", "input_image", "image"})
        expect(media_kind(Json("{\"type\":\"" + std::string(type) + "\"}").root()) == MediaKind::picture, "%s is a picture", type);
    for (const char* type : {"video_url", "input_video", "video"})
        expect(media_kind(Json("{\"type\":\"" + std::string(type) + "\"}").root()) == MediaKind::video, "%s is a video", type);
    for (const char* other : {R"({"type":"text","text":"x"})", R"({"image_url":"x"})", R"("image_url")", "null"})
        expect(!media_kind(Json(other).root()), "%s is neither", other);
}

void hashes() {
    std::mt19937 rng(11);
    std::vector<uint8_t> b(200);
    for (auto& v : b) v = static_cast<uint8_t>(rng());
    std::set<uint64_t> seen;
    for (size_t n = 0; n <= b.size(); ++n) seen.insert(content_hash(std::span(b).first(n)));
    expect(seen.size() == b.size() + 1, "each length has its own hash (%zu of %zu)", seen.size(), b.size() + 1);
    const uint64_t whole = content_hash(b);
    size_t least = 64;
    for (size_t bit = 0; bit < b.size() * 8; ++bit) {
        b[bit / 8] ^= static_cast<uint8_t>(1u << bit % 8);
        const uint64_t h = content_hash(b);
        seen.insert(h);
        least = std::min<size_t>(least, static_cast<size_t>(std::popcount(h ^ whole)));
        b[bit / 8] ^= static_cast<uint8_t>(1u << bit % 8);
    }
    expect(seen.size() == b.size() + 1 + b.size() * 8 && least >= 8, "a flipped bit changes the hash everywhere (at least %zu bits)",
           least);
    expect(content_hash(b) == whole, "the same bytes, the same hash");
}

}  // namespace

void test_inline() {
    const Section s{"inline", "RFC 4648 vectors, bad input, 300 round trips, data: URLs, eliding, 21 part shapes, the content hash"};
    base64_and_urls();
    eliding();
    shapes();
    hashes();
}

}  // namespace nibbler::media::test
