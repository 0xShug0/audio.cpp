#pragma once

#include "engine/framework/io/json.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace engine::text {

enum class PinyinStyle {
    Normal, Tone, Tone2, Tone3, Initials, Finals, FinalsTone, FinalsTone2, FinalsTone3, FirstLetter
};

struct PinyinOptions {
    PinyinStyle style = PinyinStyle::Tone3;
    bool tone_sandhi = false;
    bool neutral_tone_with_five = true;
    bool v_to_u = false;
    bool strict = true;  // Standard initials and expanded finals.
};

// Convert one syllable from marked or numbered pinyin.
std::string format_pinyin(std::string_view syllable, PinyinOptions options = {});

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

    // Copy parsed UTF-8 dictionaries once. Single-character keys in a combined
    // dictionary also supply the fallback readings for unmatched words.
    explicit MandarinPinyinReader(const io::json::Value::Object & words);
    MandarinPinyinReader(const io::json::Value::Object & characters,
        const io::json::Value::Object & phrases);

    // Own two TSV dictionaries: hexadecimal codepoint<TAB>syllable and
    // UTF-8 phrase<TAB>space-separated syllables. No trie or pronunciation normalization.
    MandarinPinyinReader(const std::filesystem::path & characters,
        const std::filesystem::path & phrases);

    // Longest phrase at each character, then character lookup. Unknown characters
    // (including punctuation/whitespace) retain their original UTF-8 bytes.
    std::vector<std::string> read_text(const std::string & text) const;

    // First readings, using pypinyin TONE3 dictionaries. Raw input uses
    // forward maximum matching. Explicit words (e.g. Jieba output) bound
    // both phrase lookup and sandhi. Non-Han runs remain literal.
    std::vector<std::string> lazy_pinyin(std::string_view text, PinyinOptions options = {}) const;
    std::vector<std::string> lazy_pinyin(const std::vector<std::string> & words, PinyinOptions options = {}) const;
    // Split runs by pypinyin Han membership, without consulting a dictionary.
    static std::vector<std::string> split_runs(std::string_view text);
    // Dictionary MMSEG. Unmatched characters are returned individually.
    std::vector<std::string> segment(std::string_view text) const;

private:
    void add_phrase(const std::string & phrase, std::vector<std::string> syllables);
    void convert(std::string_view text, bool word, const PinyinOptions * options,
        std::vector<std::string> & output) const;
    const std::vector<std::string> * match(const struct CodepointSpan * start, size_t available) const;

    std::unordered_map<uint32_t, std::string> characters_;
    std::unordered_map<std::string, std::vector<std::string>> phrases_;
    std::unordered_map<char32_t, size_t> max_length_by_first_;
};

}  // namespace engine::text
