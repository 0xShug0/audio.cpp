#pragma once

#include "engine/framework/text/word_segmentation.h"

#include "engine/framework/io/json.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace engine::text {
namespace normalization { struct Span; }

enum class PinyinStyle {
    Normal, Tone, Tone2, Tone3, Initials, Finals, FinalsTone, FinalsTone2, FinalsTone3, FirstLetter,
    Bopomofo, BopomofoFirst
};

struct PinyinOptions {
    PinyinStyle style = PinyinStyle::Tone3;
    bool tone_sandhi = false;
    bool neutral_tone_with_five = true;
    bool v_to_u = false;
    bool strict = true;  // Standard initials and expanded finals.
};

class JiebaSegmenter;

enum class HanCoverage { Pypinyin, UnifiedIdeographs };

// One entry per source character. A literal interrupts the current word.
struct PinyinReading {
    std::string value;
    enum class Kind { Syllable, Literal, Unresolved } kind;
    bool word_start;
};

struct MandarinToneOverride {
    enum class Match { Prefix, Suffix };
    Match match;
    std::u32string pattern;
    size_t index;  // Zero-based within the matched pattern.
    int tone;      // 1–5, with 5 for neutral.
    std::vector<std::u32string> exclusions = {};  // Exact words.
};

// Apply surface tones to one segmented word, before phonetic rendering.
// numeric_characters extends Unicode number categories with Han numerals.
// Supply one numbered syllable or unchanged literal per character.
// Overrides run in order after sandhi. The last match at each position wins.
void apply_mandarin_tone_sandhi(std::u32string_view word, std::vector<std::string> & readings,
    const std::vector<MandarinToneOverride> & overrides = {},
    std::u32string_view numeric_characters = {});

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

    // Prefer a multi-character entry, then resolve ambiguous characters in
    // context before consulting single-character entries. Unknowns stay literal.
    static std::vector<std::string> read_word(const io::json::Value::Object & dictionary,
        std::u32string_view word, const std::function<std::string(size_t)> & resolve);

    // Take ownership of already decoded dictionaries without a JSON round trip.
    struct Dictionary {
        std::unordered_map<uint32_t, std::string> characters;
        std::unordered_map<std::string, std::vector<std::string>> phrases;
    };
    explicit MandarinPinyinReader(Dictionary dictionary);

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
    // Segment Han runs, then match dictionary phrases within each word.
    // Restrict to the basic block for vocabularies without extension characters.
    std::vector<PinyinReading> pronounce(std::string_view text, const JiebaSegmenter & segmenter,
        HanCoverage coverage = HanCoverage::Pypinyin) const;

    using PhoneInventory = std::unordered_map<std::string, std::vector<std::string>>;
    // Emit directly from the inventory without copying a phone vector per syllable.
    // Only the last phone of a syllable carries its tone. Literals have no tone.
    template<class Emit>
    void pronounce(std::string_view input, const JiebaSegmenter & segmenter,
                   const PhoneInventory & inventory, Emit emit) const {
        for (auto & reading : pronounce(input, segmenter)) {
            if (reading.kind != PinyinReading::Kind::Syllable) {
                emit(reading.value, char{});
                continue;
            }
            const char tone = reading.value.back();
            reading.value.pop_back();
            const auto found = inventory.find(reading.value);
            if (found == inventory.end()) continue;
            const auto & phones = found->second;
            for (size_t i = 0; i < phones.size(); ++i)
                emit(phones[i], i + 1 == phones.size() ? tone : char{});
        }
    }

    std::string pinyin_text(std::string_view input, const JiebaSegmenter & segmenter,
        PinyinOptions options = {}) const;
    // Map segmented syllables through a checkpoint inventory, retaining literal text.
    std::string ipa_text(std::string_view input, const JiebaSegmenter & segmenter,
        const io::json::Value::Object & inventory, HanCoverage coverage = HanCoverage::Pypinyin) const;
    // Input must have verbalized numbers. Resolve phrases across word boundaries before clause sandhi and narrow IPA.
    std::vector<SpeechWord> ipa_words(const std::vector<normalization::Span> & spans, const JiebaSegmenter & segmenter) const;

    // Split runs by pypinyin Han membership, without consulting a dictionary.
    static std::vector<std::string> split_runs(std::string_view text);
    // Dictionary MMSEG. Unmatched characters are returned individually.
    std::vector<std::string> segment(std::string_view text) const;

private:
    void index_phrase(const std::string & phrase, size_t count);
    void add_phrase(const std::string & phrase, std::vector<std::string> syllables);
    void convert(std::string_view text, bool word, const PinyinOptions * options,
        std::vector<std::string> & output) const;
    const std::vector<std::string> * match(const struct CodepointSpan * start, size_t available) const;

    std::unordered_map<uint32_t, std::string> characters_;
    std::unordered_map<std::string, std::vector<std::string>> phrases_;
    std::unordered_map<char32_t, size_t> max_length_by_first_;
};

}  // namespace engine::text
