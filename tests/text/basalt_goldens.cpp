// The ground truth: token ids that the running Basalt server gave for tests/golden/basalt/tokenize.json (77 texts, both
// modes) and tokenize_200kb.json. Every id must match, and decoding must give the text back.
#include "tests/text/check.h"
#include "tests/text/mini_json.h"

namespace fp4::text::test {

namespace {

bool ids_of(const Json* j, std::vector<TokenId>& out) {
    if (j == nullptr) return false;
    if (j->type == Json::kString) {  // the 200 KB file may hold the list as JSON text
        Json inner;
        JsonParser p(j->str);
        return p.parse(inner) && ids_of(&inner, out);
    }
    if (j->type != Json::kArray) return false;
    out.clear();
    for (const Json& v : j->arr) out.push_back(static_cast<TokenId>(v.num));
    return true;
}

}  // namespace

void test_basalt_goldens(const Tokenizer& tok, const std::string& repo) {
    std::string file;
    Json doc;
    if (!expect(read_all(repo + "/tests/golden/basalt/tokenize.json", file), "cannot read tokenize.json")) return;
    if (!expect(JsonParser(file).parse(doc), "tokenize.json does not parse")) return;
    const Json* cases = doc.get("cases");
    if (!expect(cases != nullptr && cases->type == Json::kArray, "tokenize.json has no cases")) return;
    int plain_ok = 0, special_ok = 0, decode_ok = 0;
    std::size_t tokens = 0;
    std::vector<TokenId> want_plain, want_special, got;
    for (const Json& c : cases->arr) {
        const Json* name = c.get("name");
        const Json* text = c.get("text");
        if (!expect(name && text && ids_of(c.get("tokens_plain"), want_plain) && ids_of(c.get("tokens"), want_special),
                    "a case of tokenize.json lacks a field"))
            continue;
        tokens += want_plain.size();
        got.clear();
        tok.encode(text->str, got);
        if (expect(got == want_plain, "basalt %s (plain): first difference at token %zu", name->str.c_str(),
                   first_difference(got, want_plain)))
            ++plain_ok;
        got.clear();
        tok.encode_with_special(text->str, got);
        if (expect(got == want_special, "basalt %s (special): first difference at token %zu", name->str.c_str(),
                   first_difference(got, want_special)))
            ++special_ok;
        std::string a, b;
        tok.decode(want_plain, a);
        tok.decode(want_special, b);
        if (expect(a == text->str && b == text->str, "basalt %s: decode does not give the text", name->str.c_str()))
            ++decode_ok;
    }
    std::printf("basalt tokenize.json: %zu texts, %zu plain tokens: plain %d/%zu, special %d/%zu, decode %d/%zu exact\n",
                cases->arr.size(), tokens, plain_ok, cases->arr.size(), special_ok, cases->arr.size(), decode_ok,
                cases->arr.size());

    Json big;
    if (!expect(read_all(repo + "/tests/golden/basalt/tokenize_200kb.json", file), "cannot read tokenize_200kb.json")) return;
    if (!expect(JsonParser(file).parse(big), "tokenize_200kb.json does not parse")) return;
    const Json* text = big.get("text");
    if (!expect(text != nullptr && ids_of(big.get("tokens"), want_plain), "tokenize_200kb.json lacks a field")) return;
    got.clear();
    tok.encode(text->str, got);
    const bool p = expect(got == want_plain, "basalt 200kb (plain): %zu tokens, golden %zu, first difference at %zu",
                          got.size(), want_plain.size(), first_difference(got, want_plain));
    got.clear();
    tok.encode_with_special(text->str, got);
    const bool s = expect(got == want_plain, "basalt 200kb (special): first difference at %zu",
                          first_difference(got, want_plain));
    std::string back;
    tok.decode(want_plain, back);
    const bool d = expect(back == text->str, "basalt 200kb: decode does not give the text");
    std::printf("basalt tokenize_200kb.json: %zu bytes, %zu tokens: plain %s, special %s, decode %s\n", text->str.size(),
                want_plain.size(), p ? "exact" : "DIFFERENT", s ? "exact" : "DIFFERENT", d ? "exact" : "DIFFERENT");
}

}  // namespace fp4::text::test
