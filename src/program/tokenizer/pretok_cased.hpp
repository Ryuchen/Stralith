// src/program/tokenizer/pretok_cased.hpp - the pre-tokenizer of the cased-letter expressions (OpenAI's o200k and its
// relatives): the text split into the pieces BPE merges, the alternatives tried in order at each position, the first that
// matches taking its piece:
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   \p{N}{1,3}
//    ?[^\s\p{L}\p{N}]+[\r\n/]*
//   \s*[\r\n]+
//   \s+(?!\S)
//   \s+
// The contractions are optional (`contractions`), and the digits may go one at a time (`single_digits`: \p{N}) or in
// groups of three from the run's end (`right_digits`: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))). The letters' case classes
// are the Unicode categories; letters, numbers, marks and whitespace come from the shared table.
#pragma once

#include <cstddef>
#include <vector>

namespace stralith::program::tokenizer {

struct CasedSplit {
    bool contractions = true;    ///< the (?i:'s|'t|'re|'ve|'m|'ll|'d)? suffix of the letter alternatives
    bool right_digits = false;   ///< digit runs in groups of three from their end
    bool single_digits = false;  ///< one digit per piece (\p{N}); wins over `right_digits`
};

/// The byte offsets where the pieces of `text` end.
void pretok_cased(const char* text, size_t size, std::vector<size_t>& ends, const CasedSplit& how);

/// The `nemotron_h` pre-tokenizer: the cased-letter split with no contractions, one digit per piece and the punctuation
/// run's trailing `[\r\n/]*` (the checkpoint's `pre_tokenizer` Split regex, as llama.cpp's NEMOTRON_3_5_EMBD/TEKKEN):
///   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
///   |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
///   |\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
void pretok_nemotron_h(const char* text, size_t size, std::vector<size_t>& ends);

/// The `museglimmer` pre-tokenizer: the release's tokenizer.json Split regex, OpenAI's o200k expression (llama.cpp's
/// GPT4O pre-type), with contractions and digits in groups of three from the left, and BPE ignore_merges:
///   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
///   |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
///   |\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
void pretok_museglimmer(const char* text, size_t size, std::vector<size_t>& ends);

}  // namespace stralith::program::tokenizer
