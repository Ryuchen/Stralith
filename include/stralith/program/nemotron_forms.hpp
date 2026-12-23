// include/stralith/program/nemotron_forms.hpp - what Nemotron-H shares with the Qwen family at the text level: the
// `nemotron_h` pre-tokenizer, Qwen3.5's `<tool_call><function=...>` tool-call form and ChatML's turn tokens.
#pragma once

#include "stralith/model/adapter.hpp"
#include "stralith/program/grammar/tool_form.hpp"
#include "stralith/program/qwen_forms.hpp"

#include <cstddef>
#include <vector>

namespace stralith::program::tokenizer {
/// The `nemotron_h` pre-tokenizer: the checkpoint's `pre_tokenizer` Split regex, as the Nemotron-H tokenizer runs it
/// (BPE, with ignore_merges):
///   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
///   |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
///   |\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
/// `ends` gets where each piece of the text ends. The pack's tokenizer.json names it `nemotron_h`, and the tokenizer
/// runs it with `PreTokenizer::ignore_merges` set (Hugging Face BPE's ignore_merges).
void pretok_nemotron_h(const char* text, size_t size, std::vector<size_t>& ends);
}  // namespace stralith::program::tokenizer

namespace stralith::program {

/// `<tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n</function>\n</tool_call>`: Qwen3.5's form, which
/// the Nemotron-H chat template writes too (the model card runs vLLM's qwen3_coder tool-call parser).
inline grammar::ToolForm nemotron_tool_form() { return qwen_tool_form(); }

/// The pack's pre-tokenizer list: the name its tokenizer.json carries (`"pre": "nemotron_h"`), the checkpoint's Split
/// rule above, and Hugging Face BPE's ignore_merges (a piece that is a vocabulary entry is that token). An adapter
/// returns this from `pretokenizer()`/`pretokenizers()`.
inline std::vector<model::ModelAdapter::PreTokenizer> nemotron_pretokenizers() {
    return {{"nemotron_h", tokenizer::pretok_nemotron_h, true, false}};
}

/// The end-of-turn and turn tokens. generation_config.json's eos ids are [2, 11]: `</s>` (id 2) and `<|im_end|>` (id
/// 11, the tokenizer's own eos); a reply ends on either. The template is text-only and writes no image or video marker,
/// so the pad names are empty.  The template opens the model's turn with `<|im_start|>assistant`, but the checkpoint's
/// vocabulary has no bare "assistant" token (it encodes to two tokens, `assist` + `ant`), so there is no single-token
/// reply role to name: `reply_role` stays empty and the server's turn boundaries fall back to the turn token itself.
inline model::TokenNames nemotron_token_names() {
    return {{"</s>", "<|im_end|>"}, "<|im_start|>", "", "", "", "system"};
}

}  // namespace stralith::program
