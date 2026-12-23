// include/stralith/program/museglimmer_forms.hpp - what Muse Glimmer names at the text level: the `museglimmer`
// pre-tokenizer, its `<atem:...>` tool-call messages, the recipient reply form and its special token names.
#pragma once

#include "stralith/model/adapter.hpp"
#include "stralith/program/grammar/reply_form.hpp"
#include "stralith/program/grammar/tool_form.hpp"

#include <cstddef>
#include <vector>

namespace stralith::program::tokenizer {
/// The `museglimmer` pre-tokenizer: the release's tokenizer.json Split regex, OpenAI's o200k expression (contractions,
/// digits in groups of three from the left), run with BPE ignore_merges:
///   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
///   |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
///   |\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
/// `ends` gets where each piece of the text ends. The pack's tokenizer.json names it `museglimmer`.
void pretok_museglimmer(const char* text, size_t size, std::vector<size_t>& ends);
}  // namespace stralith::program::tokenizer

namespace stralith::program {

/// A call is a message to the tool: `<|start|>assistant to=NAME<|message|>`, then
/// `<atem:function_calls>\n<atem:invoke name="NAME">\n<atem:parameter name="KEY">VALUE</atem:parameter>\n...`
/// `</atem:invoke>\n</atem:function_calls>`, a string value as its text, any other as JSON. A later call opens a
/// message of its own after `<|eom|>`.
inline grammar::ToolForm museglimmer_tool_form() {
    grammar::ToolForm f;
    f.call_open = "<atem:function_calls>\n";
    f.call_close = "</atem:function_calls>";
    f.fn_open = "<atem:invoke name=\"";
    f.fn_mid = "\">\n";
    f.fn_close = "</atem:invoke>\n";
    f.param_open = "<atem:parameter name=\"";
    f.param_mid_text = f.param_mid_value = "\">";
    f.param_close = "</atem:parameter>\n";
    f.text_end = "</atem:parameter>";
    f.trigger = "<atem:function_calls>";
    // several calls are messages of one reply: <|eom|>, then the next to the tool (the last ends on <|eot|>)
    f.call_head = " to=";
    f.call_join = "<|eom|><|start|>assistant to=";
    f.call_join_end = "<|message|>";
    return f;
}

/// The reply's messages: ` to=self<|message|>` the thinking, ` to=user<|message|>` the answer, to=NAME a call.
inline grammar::ReplyForm museglimmer_reply_form() {
    grammar::ReplyForm f;
    f.answer_header = " to=user<|message|>";
    return f;
}

/// The pack's pre-tokenizer list: the name its tokenizer.json carries (`"pre": "museglimmer"`), the release's o200k
/// Split rule above, and Hugging Face BPE's ignore_merges (a piece that is a vocabulary entry is that token).
inline std::vector<model::ModelAdapter::PreTokenizer> museglimmer_pretokenizers() {
    return {{"museglimmer", tokenizer::pretok_museglimmer, true, false}};
}

/// The end-of-turn and turn tokens. `<|eot|>` ends a reply and `<|end_of_text|>` the text; `<|eom|>` only ends one
/// message of a reply (its reasoning to "self", an update to "commentary"), which goes on with the next
/// `<|start|>assistant`. `<|start|>` opens a message, the role word after it; `<|patch|>` holds a picture's rows and
/// `<|video|>` a video's. The release's generation_config.json eos ids are [200001, 200008], `<|end_of_text|>` and
/// `<|eot|>`.
inline model::TokenNames museglimmer_token_names() {
    return {{"<|eot|>", "<|end_of_text|>"}, "<|start|>", "<|patch|>", "<|video|>", "assistant", "system"};
}

}  // namespace stralith::program
