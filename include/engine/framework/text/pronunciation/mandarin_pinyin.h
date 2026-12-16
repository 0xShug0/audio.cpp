#pragma once

#include "engine/framework/io/json.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine::text {

// Dictionary lookup only: no normalization, segmentation, tone changes or
// pronunciation prediction. Returned syllables preserve dictionary spelling.
class MandarinPinyinReader {
public:
    // JSON values may be a space-separated string or an array of syllables.
    // Inputs are borrowed for this call only; a missing key returns an empty vector.
    static std::vector<std::string> lookup_word(
        const io::json::Value::Object & dictionary, const std::string & word);

    // Caller-segmented word: exact phrase first, otherwise individual characters.
    // A missing character reading throws rather than guessing a pronunciation.
    static std::vector<std::string> read_word(const io::json::Value::Object & phrases,
        const io::json::Value::Object & characters, const std::string & word);

    // Own two TSV dictionaries: hexadecimal codepoint<TAB>syllable and
    // UTF-8 phrase<TAB>space-separated syllables. No trie or pronunciation normalization.
    MandarinPinyinReader(const std::filesystem::path & characters,
        const std::filesystem::path & phrases);

    // Longest phrase at each character, then character lookup. Unknown characters
    // (including punctuation/whitespace) retain their original UTF-8 bytes.
    std::vector<std::string> read_text(const std::string & text) const;

private:
    std::unordered_map<uint32_t, std::string> characters_;
    std::unordered_map<std::string, std::vector<std::string>> phrases_;
    size_t max_phrase_chars_ = 0;
};

}  // namespace engine::text
