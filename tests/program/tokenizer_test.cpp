// tests/program/tokenizer_test.cpp - the C++ tokenizer: a synthetic vocabulary (always), and, given a pack's tokenizer
// directory and a golden file made by tokenizer_parity.py, exact ids against the reference tokenizer.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <string_view>

#include "stralith/program/json_scan.hpp"
#include "stralith/program/museglimmer_forms.hpp"
#include "stralith/program/nemotron_forms.hpp"
#include "stralith/program/tokenizer.hpp"
#include "pretok_cased.hpp"
#include "unicode_flags.hpp"

namespace stralith::program::tokenizer { void pretok_qwen35(const char* text, size_t size, std::vector<size_t>& ends); }

using stralith::program::Tokenizer;

namespace {
using PreTok = void (*)(const char*, size_t, std::vector<size_t>&);
constexpr PreTok kQwen35 = stralith::program::tokenizer::pretok_qwen35;
constexpr PreTok kNemotronH = stralith::program::tokenizer::pretok_nemotron_h;
constexpr PreTok kMuseglimmer = stralith::program::tokenizer::pretok_museglimmer;
}  // namespace

namespace {

int failures = 0;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

std::string read_all(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

// the byte alphabet spelling of a raw string, UTF-8
std::string spell(const std::string& raw) {
    std::string out;
    uint32_t next = 256;
    uint32_t map[256];
    for (int b = 0; b < 256; ++b) {
        const bool plain = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        map[b] = plain ? (uint32_t) b : next++;
    }
    for (unsigned char c : raw) {
        const uint32_t cp = map[c];
        if (cp < 0x80) out += (char) cp;
        else { out += (char) (0xC0 | (cp >> 6)); out += (char) (0x80 | (cp & 0x3F)); }
    }
    return out;
}

void synthetic() {
    // vocabulary: the 256 byte tokens, then merges a+b, ab+c, b+c, aa, then specials
    std::string vocab = "{", merges, types = "[";
    std::vector<std::string> toks;
    for (int b = 0; b < 256; ++b) toks.push_back(spell(std::string(1, (char) b)));
    const char* extra[] = {"ab", "abc", "bc", "aa", "aaa"};
    for (const char* e : extra) toks.push_back(e);
    toks.push_back("<|ctl|>");
    toks.push_back("<usr>");
    for (size_t i = 0; i < toks.size(); ++i) {
        std::string key;
        for (char c : toks[i]) { if (c == '"' || c == '\\') key += '\\'; key += c; }
        vocab += (i ? "," : "") + std::string("\"") + key + "\":" + std::to_string(i);
        types += (i ? "," : "") + std::string(i == 261 ? "3" : i == 262 ? "4" : "1");
    }
    vocab += "}";
    types += "]";
    merges = "b c\na b\nab c\na a\naa a";   // ranks: bc 0, ab 1, abc 2, aa 3, aaa 4
    Tokenizer t;
    std::string err;
    t.set_pretokenize(kQwen35);
    CHECK(t.load(vocab, merges, types, err));
    std::vector<int32_t> ids;
    CHECK(t.encode("abc", false, {}, {}, ids, err));
    // lowest rank first: b+c (0) beats a+b (1), so a, bc
    CHECK((ids == std::vector<int32_t>{'a', 258}));
    // the winning merge is the last pair of a 2-byte and of a 3-byte piece
    CHECK(t.encode("ab", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{256}));
    CHECK(t.encode("bc", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{258}));
    CHECK(t.encode("aab", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'a', 256}));
    CHECK(t.encode("xbc", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'x', 258}));
    CHECK(t.encode("aaa", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{260}));
    CHECK(t.encode("aaaa", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{259, 259}));
    // a long run takes the heap path and must equal the rescanning path piece by piece
    std::string longw(200, 'a');
    CHECK(t.encode(longw, false, {}, {}, ids, err));
    size_t total = 0;
    for (int32_t id : ids) total += t.token_bytes(id).size();
    CHECK(total == 200);
    CHECK(t.encode("x<|ctl|>y<usr>", false, {}, {}, ids, err));
    CHECK(ids.back() == 262 && std::find(ids.begin(), ids.end(), 261) == ids.end());
    CHECK(t.encode("x<|ctl|>y<usr>", true, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'x', 261, 'y', 262}));
    CHECK(t.encode("x<|ctl|>y", true, {{1, 8}}, {}, ids, err));
    CHECK(std::find(ids.begin(), ids.end(), 261) == ids.end());
    // A literal can cross into a plain span. A skipped span is still part of the BPE run.
    CHECK(t.encode("ab<usr><usr>", true, {{0, 1}, {3, 7}}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{256, 262, 262}));
    // An ignored control literal still consumes its overlapping user literal when controls are enabled.
    {
        Tokenizer overlap;
        overlap.set_pretokenize(kQwen35);
        CHECK(overlap.load(R"({"!":0,"<":1,"x":2,">":3,"!<x>":4,"<x>":5})", "", "[1,1,1,1,3,4]", err));
        CHECK(overlap.encode("!<x><x>", true, {{0, 1}}, {}, ids, err));
        CHECK((ids == std::vector<int32_t>{0, 1, 2, 3, 5}));
        CHECK(overlap.encode("!<x><x>", false, {{0, 1}}, {}, ids, err));
        CHECK((ids == std::vector<int32_t>{0, 5, 5}));
    }
    // plain-span edge cases: unsorted, overlapping, adjacent, empty and reversed spans match brute-force skip
    {
        const std::string ptxt = "<|ctl|>a<|ctl|>b<usr>c<|ctl|>d<usr>";
        const std::vector<Tokenizer::Span> tricky = {
            {3, 3}, {15, 10}, {16, 22}, {8, 15}, {10, 18}, {7, 8},
        };
        CHECK(t.encode(ptxt, true, tricky, {}, ids, err));
        // only first <|ctl|> (at 0), third <|ctl|> (at 22), and last <usr> (at 30) remain special
        std::vector<int32_t> want, mid;
        want.push_back(261);
        CHECK(t.encode("a<|ctl|>b<usr>c", true, {{0, 15}}, {}, mid, err));
        want.insert(want.end(), mid.begin(), mid.end());
        want.push_back(261);
        want.push_back('d');
        want.push_back(262);
        CHECK(ids == want);
        // empty and reversed spans only behave identically to no plain spans
        std::vector<int32_t> empty_ref;
        CHECK(t.encode(ptxt, true, {}, {}, empty_ref, err));
        CHECK(t.encode(ptxt, true, {{5, 5}, {12, 4}}, {}, ids, err));
        CHECK(ids == empty_ref);
    }
    // a cut: each side pre-tokenized on its own (ab, c instead of a, bc), also after a literal
    CHECK(t.encode("abc", false, {}, {2}, ids, err));
    CHECK((ids == std::vector<int32_t>{256, 'c'}));
    CHECK(t.encode("abc<|ctl|>abc", true, {}, {2, 12}, ids, err));
    CHECK((ids == std::vector<int32_t>{256, 'c', 261, 256, 'c'}));
    CHECK(t.is_special(261) && t.is_special(262));
    CHECK(!t.is_special('a') && !t.is_special(256) && !t.is_special(-1) && !t.is_special(99999));
    CHECK(t.encode("", true, {}, {}, ids, err) && ids.empty());
    // the same piece twice: the memo returns the same ids
    CHECK(t.encode("abcabc abcabc", false, {}, {}, ids, err));
    CHECK(t.encode("abcabc abcabc", false, {}, {}, ids, err));
    // ignore_merges: a piece that is an entry is that token (abc, which the merges build as a, bc); others still merge
    Tokenizer whole;
    whole.set_pretokenize(kQwen35);
    whole.set_ignore_merges(true);
    CHECK(whole.load(vocab, merges, types, err));
    CHECK(whole.encode("abc", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{257}));
    CHECK(whole.encode("abcx", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'a', 258, 'x'}));
    CHECK(whole.encode("x<|ctl|>y", true, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'x', 261, 'y'}));
    std::string bad;
    CHECK(!t.load("{\"a\":1", "", "[]", bad));
    // a merges.txt saved with CRLF line ends reads like the LF one
    Tokenizer crlf;
    crlf.set_pretokenize(kQwen35);
    CHECK(crlf.load(vocab, "b c\r\na b\r\nab c\r\na a\r\naa a\r\n", types, err));
    CHECK(crlf.encode("abc", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'a', 258}));
    CHECK(crlf.encode("aaa", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{260}));

    // qwen35 pre-tokenizer edge cases: contractions, numbers, punctuation + CRLF, whitespace lookahead, Unicode, invalid UTF-8
    auto pieces = [](std::string_view s) {
        std::vector<size_t> ends;
        stralith::program::tokenizer::pretok_qwen35(s.data(), s.size(), ends);
        std::vector<std::string> out;
        size_t start = 0;
        for (size_t e : ends) { out.emplace_back(s.substr(start, e - start)); start = e; }
        return out;
    };
    CHECK((pieces("it's YOU'RE 'll 'VE 'D") == std::vector<std::string>{"it", "'s", " YOU", "'RE", " '", "ll", " '", "VE", " '", "D"}));
    CHECK((pieces("a   b  ") == std::vector<std::string>{"a", "  ", " b", "  "}));
    CHECK((pieces(" ") == std::vector<std::string>{" "}));
    CHECK((pieces(" !!\r\n12") == std::vector<std::string>{" !!\r\n", "1", "2"}));
    CHECK((pieces(" \t\r\n  x") == std::vector<std::string>{" \t\r\n", " ", " x"}));
    CHECK((pieces("caf\xC3\xA9 \xE4\xB8\xAD\xE6\x96\x87\xE3\x80\x80\xE3\x80\x80x") ==
           std::vector<std::string>{"caf\xC3\xA9", " \xE4\xB8\xAD\xE6\x96\x87", "\xE3\x80\x80", "\xE3\x80\x80x"}));
    CHECK((pieces("\xFF\xFE" "abc") == std::vector<std::string>{"\xFF\xFE", "abc"}));
    CHECK((pieces("\xFF" "abc") == std::vector<std::string>{"\xFF" "abc"}));

    // kAsciiFlags matches cpt_flag_table() for every ASCII code point
    {
        const uint16_t* tbl = stralith::program::tokenizer::cpt_flag_table();
        for (uint32_t c = 0; c < 128; ++c) CHECK(stralith::program::tokenizer::kAsciiFlags[c] == tbl[c]);
    }
}

void cased_digits() {
    using stralith::program::tokenizer::pretok_cased;
    // Count digits by code point, emit byte offsets and restart after punctuation.
    const std::string text = "12\xD9\xA3" "4567.12345";
    std::vector<size_t> ends;
    pretok_cased(text.data(), text.size(), ends, {false, true});
    CHECK((ends == std::vector<size_t>{1, 5, 8, 9, 11, 14}));
    pretok_cased(text.data(), text.size(), ends, {true, false});
    CHECK((ends == std::vector<size_t>{4, 7, 8, 9, 12, 14}));
}

void nemotron_h() {
    using stralith::program::tokenizer::pretok_cased;
    using stralith::program::tokenizer::pretok_nemotron_h;
    using stralith::program::tokenizer::pretok_qwen35;
    auto pieces = [](void (*fn)(const char*, size_t, std::vector<size_t>&), std::string_view s) {
        std::vector<size_t> ends;
        fn(s.data(), s.size(), ends);
        std::vector<std::string> out;
        size_t start = 0;
        for (size_t e : ends) { out.emplace_back(s.substr(start, e - start)); start = e; }
        return out;
    };
    auto nem = [&](std::string_view s) { return pieces(pretok_nemotron_h, s); };
    // no contraction suffix (Mistral5's Tekken keeps "it's" whole; here the prefix takes "'s" on its own), one digit
    // per piece, and the cased-letter split: camelCase breaks where qwen35's all-letters run does not
    CHECK((nem("it's we're I'll they'd") == std::vector<std::string>{
               "it", "'s", " we", "'re", " I", "'ll", " they", "'d"}));
    CHECK((pieces(pretok_qwen35, "it's") == std::vector<std::string>{"it", "'s"}));
    CHECK((nem("1234567890") == std::vector<std::string>{"1", "2", "3", "4", "5", "6", "7", "8", "9", "0"}));
    CHECK((nem("12\xD9\xA3" "4567.12345") == std::vector<std::string>{
               "1", "2", "\xD9\xA3", "4", "5", "6", "7", ".", "1", "2", "3", "4", "5"}));
    CHECK((nem("a/b") == std::vector<std::string>{"a", "/b"}));
    CHECK((nem("a//b") == std::vector<std::string>{"a", "//", "b"}));
    CHECK((nem("a/b/\r\n") == std::vector<std::string>{"a", "/b", "/\r\n"}));
    CHECK((nem("Hello, world!") == std::vector<std::string>{"Hello", ",", " world", "!"}));
    CHECK((nem("XMLHttpRequest") == std::vector<std::string>{"XMLHttp", "Request"}));
    CHECK((pieces(pretok_qwen35, "XMLHttpRequest") == std::vector<std::string>{"XMLHttpRequest"}));
    CHECK((nem("foo_bar") == std::vector<std::string>{"foo", "_bar"}));
    CHECK((nem("a   b  ") == std::vector<std::string>{"a", "  ", " b", "  "}));
    CHECK((nem(" !!\r\n12") == std::vector<std::string>{" !!\r\n", "1", "2"}));
    CHECK((nem("caf\xC3\xA9 \xE4\xB8\xAD\xE6\x96\x87") == std::vector<std::string>{"caf\xC3\xA9", " \xE4\xB8\xAD\xE6\x96\x87"}));
    // a combining mark stays in the punctuation run (qwen35 keeps marks out of it): the two splits differ here too
    CHECK((nem("!`\xCC\x81" "a") == std::vector<std::string>{"!`\xCC\x81", "a"}));
    CHECK((pieces(pretok_qwen35, "!`\xCC\x81" "a") == std::vector<std::string>{"!`", "\xCC\x81" "a"}));
    // the named split is the cased split with no contractions and single digits
    for (const char* s : {"it's", "12\xD9\xA3" "45", "XMLHttpRequest", "a/b/\r\n", " !!\r\n12", "e\xCC\x81" "x", "a   b  "}) {
        std::vector<size_t> a, b;
        pretok_nemotron_h(s, std::strlen(s), a);
        pretok_cased(s, std::strlen(s), b, {false, false, true});
        CHECK(a == b);
    }
}

void nemotron_forms() {
    // the hooks a Nemotron-H adapter names: Qwen3.5's XML tool form and ChatML's turn tokens; both eos ids
    const auto form = stralith::program::nemotron_tool_form();
    const auto qwen = stralith::program::qwen_tool_form();
    CHECK(form.call_open == qwen.call_open && form.call_open == "<tool_call>\n");
    CHECK(form.call_close == qwen.call_close && form.call_close == "\n</tool_call>");
    CHECK(form.fn_open == "<function=" && form.fn_mid == ">\n" && form.fn_close == "</function>");
    CHECK(form.param_open == "<parameter=" && form.param_close == "\n</parameter>\n");
    const auto names = stralith::program::nemotron_token_names();
    CHECK((names.eos == std::vector<std::string>{"</s>", "<|im_end|>"}));
    CHECK(names.turn == "<|im_start|>");
    // `assistant` is not one token in the checkpoint vocabulary (the template's `<|im_start|>assistant` encodes the
    // role as two tokens), so no single-token reply role is named; `system` is one token.
    CHECK(names.reply_role.empty() && names.system_role == "system");
    CHECK(names.image_pad.empty() && names.video_pad.empty());
    const auto pres = stralith::program::nemotron_pretokenizers();
    CHECK(pres.size() == 1);
    CHECK(std::string(pres[0].name) == "nemotron_h");
    CHECK(pres[0].split == stralith::program::tokenizer::pretok_nemotron_h);
    CHECK(pres[0].ignore_merges && !pres[0].sentencepiece);
}

void museglimmer_h() {
    using stralith::program::tokenizer::pretok_cased;
    using stralith::program::tokenizer::pretok_museglimmer;
    auto pieces = [](void (*fn)(const char*, size_t, std::vector<size_t>&), std::string_view s) {
        std::vector<size_t> ends;
        fn(s.data(), s.size(), ends);
        std::vector<std::string> out;
        size_t start = 0;
        for (size_t e : ends) { out.emplace_back(s.substr(start, e - start)); start = e; }
        return out;
    };
    auto mg = [&](std::string_view s) { return pieces(pretok_museglimmer, s); };
    // OpenAI's o200k expression: contractions stay whole, digits in groups of three from the left, camelCase breaks.
    CHECK((mg("it's we're I'll they'd") == std::vector<std::string>{"it's", " we're", " I'll", " they'd"}));
    CHECK((mg("1234567890") == std::vector<std::string>{"123", "456", "789", "0"}));
    CHECK((mg("12\xD9\xA3" "4567.12345") == std::vector<std::string>{"12\xD9\xA3", "456", "7", ".", "123", "45"}));
    CHECK((mg("XMLHttpRequest") == std::vector<std::string>{"XMLHttp", "Request"}));
    CHECK((mg("a/b/\r\n") == std::vector<std::string>{"a", "/b", "/\r\n"}));
    CHECK((mg("foo_bar") == std::vector<std::string>{"foo", "_bar"}));
    CHECK((mg("Hello, world!") == std::vector<std::string>{"Hello", ",", " world", "!"}));
    CHECK((mg(" !!\r\n12") == std::vector<std::string>{" !!\r\n", "12"}));
    CHECK((mg("caf\xC3\xA9 \xE4\xB8\xAD\xE6\x96\x87") == std::vector<std::string>{"caf\xC3\xA9", " \xE4\xB8\xAD\xE6\x96\x87"}));
    CHECK((mg("!`\xCC\x81" "a") == std::vector<std::string>{"!`\xCC\x81", "a"}));
    CHECK((mg("O'Reilly") == std::vector<std::string>{"O'Re", "illy"}));
    CHECK((mg("a   b  ") == std::vector<std::string>{"a", "  ", " b", "  "}));
    // the named split is the cased split with contractions and left-aligned digit groups
    for (const char* s : {"it's", "1234567890", "12\xD9\xA3" "4567.12345", "XMLHttpRequest", "a/b/\r\n",
                          " !!\r\n12", "e\xCC\x81" "x", "a   b  "}) {
        std::vector<size_t> a, b;
        pretok_museglimmer(s, std::strlen(s), a);
        pretok_cased(s, std::strlen(s), b, {true, false});
        CHECK(a == b);
    }
    // the model's pre-tokenizer runs with ignore_merges: a piece that is a vocabulary entry is that one token
    Tokenizer whole;
    whole.set_pretokenize(kMuseglimmer);
    whole.set_ignore_merges(true);
    std::string err;
    CHECK(whole.load("{\"a\":0,\"b\":1,\"ab\":2}", "a b", "[1,1,1]", err));
    std::vector<int32_t> ids;
    CHECK(whole.encode("ab", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{2}));
}

void museglimmer_forms() {
    // the hooks the Muse Glimmer adapter names: the o200k split, the Atem call form, the recipient reply form and tokens
    const auto form = stralith::program::museglimmer_tool_form();
    CHECK(form.call_open == "<atem:function_calls>\n" && form.call_close == "</atem:function_calls>");
    CHECK(form.fn_open == "<atem:invoke name=\"" && form.fn_mid == "\">\n" && form.fn_close == "</atem:invoke>\n");
    CHECK(form.param_open == "<atem:parameter name=\"" && form.param_mid_text == "\">" &&
          form.param_mid_value == "\">" && form.param_close == "</atem:parameter>\n");
    CHECK(form.text_end == "</atem:parameter>" && form.trigger == "<atem:function_calls>");
    CHECK(form.call_head == " to=" && form.call_join == "<|eom|><|start|>assistant to=" &&
          form.call_join_end == "<|message|>");
    CHECK(form.calls_share_block == false && form.json_args == false);
    const auto reply = stralith::program::museglimmer_reply_form();
    CHECK(reply.answer_header == " to=user<|message|>" && reply.header.empty());
    const auto names = stralith::program::museglimmer_token_names();
    CHECK((names.eos == std::vector<std::string>{"<|eot|>", "<|end_of_text|>"}));
    CHECK(names.turn == "<|start|>" && names.image_pad == "<|patch|>" && names.video_pad == "<|video|>");
    CHECK(names.reply_role == "assistant" && names.system_role == "system");
    const auto pres = stralith::program::museglimmer_pretokenizers();
    CHECK(pres.size() == 1);
    CHECK(std::string(pres[0].name) == "museglimmer");
    CHECK(pres[0].split == stralith::program::tokenizer::pretok_museglimmer);
    CHECK(pres[0].ignore_merges && !pres[0].sentencepiece);
}

void empty_merges() {
    // a BPE vocabulary with no merges (a tiny fixture, or any model whose tokenizer.json has merges: []): merges_txt is
    // empty, each a..p piece falls back to its single-byte token, and ignore_merges keeps whole entries when they exist
    std::string vocab = "{", types = "[";
    for (int i = 0; i < 16; ++i) {
        if (i) { vocab += ','; types += ','; }
        vocab += std::string("\"") + (char) ('a' + i) + "\":" + std::to_string(i);
        types += "1";
    }
    vocab += "}";
    types += "]";
    Tokenizer t;
    std::string err;
    t.set_pretokenize(kNemotronH);
    t.set_ignore_merges(true);
    CHECK(t.load(vocab, "", types, err));
    std::vector<int32_t> ids;
    CHECK(t.encode("ehho", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{4, 7, 7, 14}));
    CHECK(t.encode("ab", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{0, 1}));
    std::string back;
    for (int32_t id : ids) back += t.token_bytes(id);
    CHECK(back == "ab");
    // one blank line is a malformed merge line, not an empty table: empty is the only way to spell "no merges"
    CHECK(!t.load(vocab, "\n", types, err));
    CHECK(t.load(vocab, "", types, err));
}

void sentencepiece() {
    auto pretok_whole = [](const char*, size_t size, std::vector<size_t>& ends) {
        ends.clear();
        if (size > 0) ends.push_back(size);
    };
    auto json_esc = [](const std::string& s) {
        std::string out;
        for (char c : s) {
            if (c == '"' || c == '\\') out += '\\';
            out += c;
        }
        return out;
    };

    // Vocabulary: 256 <0xNN> byte-fallback tokens (0..255, type 6), selected ASCII & UTF-8 single chars (type 1),
    // merged tokens (type 1), and special tokens (type 3 and type 4). 'z' and U+1F389 are omitted for byte fallback.
    std::vector<std::string> toks;
    std::vector<int> tys;
    for (int b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof buf, "<0x%02X>", b);
        toks.push_back(buf);
        tys.push_back(6);
    }
    const char* singles[] = {" ", "a", "b", "c", "x", "\xC3\xA9", "\xE4\xB8\xAD", "\xE6\x96\x87"};
    for (const char* s : singles) { toks.push_back(spell(s)); tys.push_back(1); }
    // ids: 256=" ", 257="a", 258="b", 259="c", 260="x", 261=U+00E9, 262=U+4E2D, 263=U+6587
    const char* merged_toks[] = {"bc", "ab", "abc", "aa", "aaa", " a", " ab", "\xE4\xB8\xAD\xE6\x96\x87"};
    for (const char* s : merged_toks) { toks.push_back(spell(s)); tys.push_back(1); }
    // ids: 264="bc", 265="ab", 266="abc", 267="aa", 268="aaa", 269=" a", 270=" ab", 271="中文"
    toks.push_back("<|ctl|>"); tys.push_back(3);   // 272
    toks.push_back("<usr>");   tys.push_back(4);   // 273
    toks.push_back("q");       tys.push_back(3);   // 274 (control single ASCII: must not enter chars_/spm_ascii_)

    std::string vocab = "{", types = "[";
    for (size_t i = 0; i < toks.size(); ++i) {
        if (i) { vocab += ','; types += ','; }
        vocab += "\"" + json_esc(toks[i]) + "\":" + std::to_string(i);
        types += std::to_string(tys[i]);
    }
    vocab += '}';
    types += ']';

    // Ranks: 0:b+c->bc, 1:a+b->ab, 2:ab+c->abc, 3:a+a->aa, 4:aa+a->aaa, 5:" "+a->" a", 6:" "+ab->" ab", 7:中+文->中文
    const std::string merges =
        "b c\na b\nab c\na a\naa a\n" +
        spell(" ") + " a\n" +
        spell(" ") + " ab\n" +
        spell("\xE4\xB8\xAD") + " " + spell("\xE6\x96\x87");

    Tokenizer t;
    std::string err;
    t.set_pretokenize(pretok_whole);
    t.set_sentencepiece(true);
    CHECK(t.load(vocab, merges, types, err));

    std::vector<int32_t> ids;
    // Length-1 ASCII direct hit, space hit, and missing-ASCII byte fallback
    CHECK(t.encode("a", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{257}));
    CHECK(t.encode(" ", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{256}));
    CHECK(t.encode("z", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{'z'}));
    CHECK(t.encode("azb", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{257, 'z', 258}));
    // Single-char type-3 control token stays byte fallback when parse_special is false, special when true
    CHECK(t.encode("q", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{'q'}));
    CHECK(t.encode("q", true, {}, {}, ids, err) && (ids == std::vector<int32_t>{274}));

    // U+2581 space normalization (length 1, merged with following tokens, and truncated prefix fallback)
    CHECK(t.encode("\xE2\x96\x81", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{256}));
    CHECK(t.encode("\xE2\x96\x81" "a", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{269}));
    CHECK(t.encode("\xE2\x96\x81" "ab", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{270}));
    CHECK(t.encode("\xE2\x96", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{0xE2, 0x96}));
    CHECK(t.encode("\xE2", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{0xE2}));

    // Multi-byte UTF-8 hits, merges, and <0xNN> fallback for missing emoji
    CHECK(t.encode("\xC3\xA9", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{261}));
    CHECK(t.encode("\xE4\xB8\xAD\xE6\x96\x87", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{271}));
    CHECK(t.encode("\xF0\x9F\x8E\x89", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{0xF0, 0x9F, 0x8E, 0x89}));
    // Piece > 48 raw bytes that decodes to <= 48 symbols (takes stack scan after decode)
    std::string cjk_piece;
    for (int i = 0; i < 20; ++i) cjk_piece += "\xE4\xB8\xAD\xE6\x96\x87";   // 120 bytes -> 40 chars -> 20 merged tokens
    CHECK(t.encode(cjk_piece, false, {}, {}, ids, err) && ids == std::vector<int32_t>(20, 271));

    // Reference O(N^2) SentencePiece BPE over the same rules: verify exact stack-scan (<=48) vs heap (>48) parity
    auto spm_ref = [](std::string_view s) {
        std::vector<int32_t> sym;
        for (size_t i = 0; i < s.size();) {
            const uint8_t b = (uint8_t) s[i];
            size_t len = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : (b >> 3) == 30 ? 4 : 1;
            if (i + len > s.size()) len = 1;
            std::string_view ch = s.substr(i, len);
            if (ch == "\xE2\x96\x81") ch = " ";
            int32_t id = -1;
            if (ch == " ") id = 256;
            else if (ch == "a") id = 257;
            else if (ch == "b") id = 258;
            else if (ch == "c") id = 259;
            else if (ch == "x") id = 260;
            else if (ch == "\xC3\xA9") id = 261;
            else if (ch == "\xE4\xB8\xAD") id = 262;
            else if (ch == "\xE6\x96\x87") id = 263;
            if (id >= 0) sym.push_back(id);
            else for (size_t j = 0; j < len; ++j) sym.push_back((uint8_t) s[i + j]);
            i += len;
        }
        struct Rule { int32_t l, r, res; uint32_t rank; };
        const Rule rules[] = {
            {258, 259, 264, 0}, {257, 258, 265, 1}, {265, 259, 266, 2}, {257, 257, 267, 3},
            {267, 257, 268, 4}, {256, 257, 269, 5}, {256, 265, 270, 6}, {262, 263, 271, 7},
        };
        for (;;) {
            size_t best_pos = 0;
            uint32_t best_rank = 0xFFFFFFFFu;
            int32_t best_res = -1;
            for (size_t i = 0; i + 1 < sym.size(); ++i) {
                for (const Rule& r : rules) {
                    if (sym[i] == r.l && sym[i + 1] == r.r && r.rank < best_rank) {
                        best_rank = r.rank;
                        best_pos = i;
                        best_res = r.res;
                    }
                }
            }
            if (best_res < 0) break;
            sym[best_pos] = best_res;
            sym.erase(sym.begin() + (std::ptrdiff_t) (best_pos + 1));
        }
        return sym;
    };

    const char* patterns[] = {"a", "ab", "abc", "aab", "abcb", "aaaab", " ab", "\xE2\x96\x81" "abcz\xE4\xB8\xAD\xE6\x96\x87\xF0\x9F\x8E\x89"};
    for (const char* pat : patterns) {
        std::string s;
        for (int len = 1; len <= 64; ++len) {
            while (s.size() < (size_t) len) s += pat;
            std::string sub = s.substr(0, (size_t) len);
            CHECK(t.encode(sub, false, {}, {}, ids, err));
            CHECK(ids == spm_ref(sub));
        }
        std::string big;
        while (big.size() < 160) big += pat;
        CHECK(t.encode(big, false, {}, {}, ids, err));
        CHECK(ids == spm_ref(big));
    }

    // SentencePiece vocabulary without a space (" ") token: literal " " uses <0x20>, U+2581 falls back to 3 bytes
    std::string v_ns = "{", ty_ns = "[";
    for (int b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof buf, "<0x%02X>", b);
        if (b) { v_ns += ','; ty_ns += ','; }
        v_ns += std::string("\"") + buf + "\":" + std::to_string(b);
        ty_ns += '6';
    }
    v_ns += ",\"a\":256,\"b\":257,\"ab\":258}";
    ty_ns += ",1,1,1]";
    Tokenizer t_ns;
    t_ns.set_pretokenize(pretok_whole);
    t_ns.set_sentencepiece(true);
    CHECK(t_ns.load(v_ns, "a b", ty_ns, err));
    CHECK(t_ns.encode(" ", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{0x20}));
    CHECK(t_ns.encode("\xE2\x96\x81", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{0xE2, 0x96, 0x81}));
    CHECK(t_ns.encode(" \xE2\x96\x81" "ab", false, {}, {}, ids, err) &&
          (ids == std::vector<int32_t>{0x20, 0xE2, 0x96, 0x81, 258}));
}

int parity(const std::string& dir, const std::string& golden) {
    Tokenizer t;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    // the rule the pack names
    const std::string cfg = read_all(dir + "/tokenizer.json");
    const bool nemotron_h = cfg.find("\"pre\": \"nemotron_h\"") != std::string::npos;
    t.set_pretokenize(nemotron_h ? kNemotronH : kQwen35);
    t.set_ignore_merges(nemotron_h || cfg.find("\"pre\": \"qwen4\"") != std::string::npos);
    if (!t.load(read_all(dir + "/vocab.json"), read_all(dir + "/merges.txt"), read_all(dir + "/token_type.json"), err)) {
        std::fprintf(stderr, "load: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "load %.0f ms, %zu tokens\n",
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), t.vocab_size());
    const std::string g = read_all(golden);
    size_t pos = 0, cases = 0, bad = 0;
    while (pos < g.size()) {
        const size_t nl = g.find('\n', pos);
        char name[512];
        int special = 0, nplain = 0;
        unsigned long nbytes = 0, nids = 0;
        if (std::sscanf(g.c_str() + pos, "CASE %511s %d %lu %lu %d", name, &special, &nbytes, &nids, &nplain) != 5) {
            std::fprintf(stderr, "golden: bad header at %zu\n", pos);
            return 1;
        }
        pos = nl + 1;
        const std::string text = g.substr(pos, nbytes);
        pos += nbytes + 1;
        const size_t sl = g.find('\n', pos);
        std::vector<Tokenizer::Span> plain;
        {
            std::string spans = g.substr(pos, sl - pos);
            size_t p = 0;
            while (p < spans.size()) {
                size_t a = 0, b = 0;
                int used = 0;
                if (std::sscanf(spans.c_str() + p, "%zu:%zu%n", &a, &b, &used) != 2) break;
                plain.push_back({a, b});
                p += (size_t) used;
                if (p < spans.size() && spans[p] == ',') ++p;
            }
        }
        pos = sl + 1;
        const size_t cl = g.find('\n', pos);
        std::vector<size_t> cuts;
        for (const char* p = g.c_str() + pos; p < g.c_str() + cl;) {
            char* e = nullptr;
            cuts.push_back((size_t) std::strtoull(p, &e, 10));
            p = *e == ',' ? e + 1 : e;
            if (e == p && p < g.c_str() + cl) break;
        }
        pos = cl + 1;
        const size_t il = g.find('\n', pos);
        std::vector<int32_t> want;
        {
            const char* p = g.c_str() + pos;
            const char* end = g.c_str() + il;
            while (p < end) {
                char* e = nullptr;
                want.push_back((int32_t) std::strtol(p, &e, 10));
                p = e < end && *e == ',' ? e + 1 : e;
                if (e == p && p < end) break;
            }
        }
        pos = il + 1;
        std::vector<int32_t> got;
        ++cases;
        const bool ok = t.encode(text, special != 0, plain, cuts, got, err);
        std::string back;
        for (int32_t id : got) back += t.token_bytes(id);
        if (!ok || got != want || back != text) {
            ++bad;
            size_t d = 0;
            while (d < got.size() && d < want.size() && got[d] == want[d]) ++d;
            std::fprintf(stderr, "MISMATCH %s: got %zu ids, want %zu, first difference at %zu%s%s\n", name, got.size(),
                         want.size(), d, ok ? "" : ", error: ", ok ? "" : err.c_str());
            if (back != text) std::fprintf(stderr, "  round trip differs\n");
        }
    }
    std::fprintf(stderr, "%zu cases, %zu mismatches\n", cases, bad);
    return bad == 0 ? 0 : 1;
}

void json_scan_edges() {
    using stralith::program::json::Scan;
    auto check_ok = [](std::string_view src, std::string_view want) {
        Scan s1{src};
        std::string got = "stale";
        CHECK(s1.str(got) && got == want && s1.i == src.size());
        Scan s2{src};
        std::string_view gv;
        std::string scratch = "stale";
        CHECK(s2.str_view(gv, scratch) && gv == want && s2.i == src.size());
    };
    auto check_bad = [](std::string_view src) {
        Scan s1{src};
        std::string got;
        CHECK(!s1.str(got));
        Scan s2{src};
        std::string_view gv;
        std::string scratch;
        CHECK(!s2.str_view(gv, scratch));
    };

    check_ok("\"\"", "");
    check_ok("  \t\r\n  \"ok\"", "ok");
    // Unescaped lengths crossing every 8-byte SWAR lane boundary
    for (size_t len = 0; len <= 35; ++len) {
        std::string plain(len, 'a');
        for (size_t k = 0; k < len; ++k) plain[k] = (char) ('a' + (k % 26));
        check_ok("\"" + plain + "\"", plain);
    }
    // Escapes at every alignment offset modulo 8
    for (size_t pre = 0; pre <= 16; ++pre) {
        const std::string p(pre, 'x');
        check_ok("\"" + p + "\\n\\t\\r\\b\\f\\\"\\\\\\/tail\"", p + "\n\t\r\b\f\"\\/tail");
        check_ok("\"" + p + "\\u0041\\u00e9\\u4E2D\\uD83D\\uDE00end\"", p + "A\xC3\xA9\xE4\xB8\xAD\xF0\x9F\x98\x80" "end");
    }
    // Lone high surrogate and adjacent escapes
    check_ok("\"\\uD83Dabc\"", "\xED\xA0\xBD" "abc");
    check_ok("\"\\\\\\\\\\\"\\\"\"", "\\\\\"\"");
    // Embedded NUL byte inside JSON string
    {
        const std::string with_nul = std::string("\"ab", 3) + std::string(1, '\0') + std::string("cd\"", 3);
        const std::string want_nul = std::string("ab", 2) + std::string(1, '\0') + std::string("cd", 2);
        check_ok(with_nul, want_nul);
    }
    // Malformed inputs
    check_bad("");
    check_bad("abc");
    check_bad("\"");
    check_bad("\"unterminated");
    check_bad("\"trailing\\");
    check_bad("\"bad\\u12\"");
    check_bad("\"bad\\u123G\"");
    check_bad("\"bad\\uD83D\\u12\"");
    check_bad("\"bad\\uD83D\\uZZZZ\"");
}

void memo_and_map_edges() {
    auto pretok_whole = [](const char*, size_t size, std::vector<size_t>& ends) {
        ends.clear();
        if (size > 0) ends.push_back(size);
    };

    // Vocabulary with all 256 bytes, merged tokens, impure duplicate collision, empty token, and specials.
    std::vector<std::string> toks;
    std::vector<int> tys;
    for (int b = 0; b < 256; ++b) {
        toks.push_back(spell(std::string(1, (char) b)));
        tys.push_back(1);
    }
    toks.push_back("ab"); tys.push_back(1);                     // 256
    toks.push_back("cd"); tys.push_back(1);                     // 257
    toks.push_back("abcd"); tys.push_back(1);                   // 258
    toks.push_back("abcdefgh"); tys.push_back(1);               // 259 (len 8, unmerged -> ignore_merges only)
    toks.push_back("abcdefghi"); tys.push_back(1);              // 260 (len 9, unmerged -> ignore_merges only)
    toks.push_back(""); tys.push_back(1);                       // 261 (empty token in vocab)
    toks.push_back("<|s3|>"); tys.push_back(3);                 // 262 (control special)
    toks.push_back("<|s4|>"); tys.push_back(4);                 // 263 (user special)
    // Impure vs pure collision: id 264 is impure ("a" + U+4E2D), id 265 is pure spell of same UTF-8 bytes
    toks.push_back("a\xE4\xB8\xAD"); tys.push_back(1);          // 264 (impure)
    toks.push_back(spell("a\xE4\xB8\xAD")); tys.push_back(1);   // 265 (pure: must win collision)

    std::string vocab = "{", types = "[";
    for (size_t i = 0; i < toks.size(); ++i) {
        std::string key;
        for (char c : toks[i]) {
            if (c == '"' || c == '\\') key += '\\';
            key += c;
        }
        if (i) { vocab += ','; types += ','; }
        vocab += "\"" + key + "\":" + std::to_string(i);
        types += std::to_string(tys[i]);
    }
    vocab += '}';
    types += ']';
    const std::string merges = "a b\nc d\nab cd";

    // Build with ignore_merges, verify pure wins collision and specials/impure are excluded from whole_.
    Tokenizer t;
    std::string err;
    t.set_pretokenize(pretok_whole);
    t.set_ignore_merges(true);
    CHECK(t.load(vocab, merges, types, err));
    std::vector<int32_t> ids;
    CHECK(t.encode("abcdefgh", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{259}));
    CHECK(t.encode("abcdefghi", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{260}));
    CHECK(t.encode("a\xE4\xB8\xAD", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{265}));
    // Special type-3 token with parse_special=false must NOT be matched as a whole_ token
    CHECK(t.encode("<|s3|>", false, {}, {}, ids, err) && ids.size() > 1);
    CHECK(t.encode("<|s3|>", true, {}, {}, ids, err) && (ids == std::vector<int32_t>{262}));

    // Embedded NUL bytes across inline (1..8) and out-of-line (9..64) memo keys must never collide
    const std::string nul_cases[] = {
        std::string("\0", 1),
        std::string("\0\0", 2),
        std::string("a\0", 2),
        std::string("a\0b", 3),
        std::string("ab\0cd", 5),
        std::string("0123456\0", 8),
        std::string("01234567\0", 9),
        std::string("01234567\0a", 10),
    };
    for (const std::string& s : nul_cases) {
        std::vector<int32_t> cold, warm;
        CHECK(t.encode(s, false, {}, {}, cold, err));
        CHECK(t.encode(s, false, {}, {}, warm, err));
        CHECK(cold == warm);
        std::string back;
        for (int32_t id : warm) back += t.token_bytes(id);
        CHECK(back == s);
    }

    // Trigger memo_grow() past initial 4096 capacity with mix of <=8 and >8 keys, 1-token and multi-token values
    std::vector<std::string> many_pieces;
    std::vector<std::vector<int32_t>> expected_ids;
    many_pieces.reserve(2600);
    expected_ids.reserve(2600);
    for (int i = 0; i < 2600; ++i) {
        std::string p;
        if (i % 3 == 0) {
            p = "ab" + std::to_string(i);          // 3..6 bytes (inline key), multi-token
        } else if (i % 3 == 1) {
            p = "abcd_long_" + std::to_string(i);  // 11..14 bytes (out-of-line key), multi-token
        } else {
            p = std::string(1, (char) ('a' + (i % 26))) + std::to_string(i);
        }
        many_pieces.push_back(p);
        std::vector<int32_t> cur;
        CHECK(t.encode(p, false, {}, {}, cur, err));
        expected_ids.push_back(std::move(cur));
    }
    // Re-verify all 2600 entries after memo_grow() rehashed the table
    for (size_t i = 0; i < many_pieces.size(); ++i) {
        CHECK(t.encode(many_pieces[i], false, {}, {}, ids, err));
        CHECK(ids == expected_ids[i]);
    }

    // Copy and move semantics: copies/moves own independent tables with no dangling pointers into raw_
    {
        Tokenizer copy_tok = t;
        Tokenizer move_tok = std::move(copy_tok);
        CHECK(move_tok.encode("abcdefgh", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{259}));
        CHECK(move_tok.encode("abcdefghi", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{260}));
        CHECK(move_tok.encode(many_pieces[1234], false, {}, {}, ids, err) && ids == expected_ids[1234]);
    }

    // Reloading with sparse/out-of-order ids and empty types resets whole_ and memo_ cleanly
    t.set_ignore_merges(false);
    CHECK(t.load("{\"z\":10,\"a\":0,\"b\":1,\"ab\":2}", "a b", "[]", err));
    CHECK(t.vocab_size() == 11);
    CHECK(t.encode("ab", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{2}));
    CHECK(t.encode("z", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{10}));
    CHECK(!t.encode("x", false, {}, {}, ids, err));   // missing single byte returns false cleanly
}

}  // namespace

int main(int argc, char** argv) {
    synthetic();
    cased_digits();
    nemotron_h();
    nemotron_forms();
    museglimmer_h();
    museglimmer_forms();
    empty_merges();
    sentencepiece();
    json_scan_edges();
    memo_and_map_edges();
    if (failures) return 1;
    if (argc >= 3) return parity(argv[1], argv[2]);
    std::printf("tokenizer_test: synthetic checks passed\n");
    return 0;
}
