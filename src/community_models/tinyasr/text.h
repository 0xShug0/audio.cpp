#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace engine::community_models::tinyasr {

// Printed form of a vocabulary entry: "<dup:xx:P>" (a language's own copy of the shared piece P) prints what P prints,
// other "<...>" entries print nothing. The word marker U+2581 is kept.
std::string token_text(const std::string & token);

std::string decode_tokens(const std::vector<std::string> & vocabulary, const std::vector<int32_t> & tokens);

struct TokenWord {
    std::string text;
    size_t first_token = 0;
    size_t last_token = 0;
};
std::vector<TokenWord> split_words(const std::vector<std::string> & vocabulary, const std::vector<int32_t> & tokens);

// Clean-up of one segment's text, inferred from the published recognizer's output: no straight double quotes, no
// unpaired guillemets, a capital first letter and, if asked for, a sentence mark at the end. Text without letters or
// digits is dropped.
std::string finish_segment(std::string text, bool add_full_stop = true);

}  // namespace engine::community_models::tinyasr
