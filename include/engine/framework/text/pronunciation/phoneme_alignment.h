#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <utility>

namespace engine::text {

struct WordPhoneRanges {
    // Inclusive stream indices per word. An unmatched word has {-1, -1}.
    std::vector<std::pair<int64_t, int64_t>> ranges;
    size_t edits;
    size_t reference_size;
};

WordPhoneRanges align_word_phonemes(const std::vector<std::string> & stream,
    const std::vector<std::vector<std::string>> & words);

} // namespace engine::text
