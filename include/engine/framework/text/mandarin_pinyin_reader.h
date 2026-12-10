#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace engine::text {

// Canonical lexical pronunciation: lowercase, ü/u: represented by v, tones 1–5.
// Parsing accepts numbered or accented syllables; bare syllables and tone 0
// become neutral tone 5. This does not infer pronunciation or apply tone sandhi.
class MandarinPinyinSyllable {
public:
    explicit MandarinPinyinSyllable(std::string_view pronunciation);

    const std::string & spelling() const noexcept { return spelling_; }
    unsigned tone() const noexcept { return tone_; }
    std::string numbered() const;

private:
    std::string spelling_;
    unsigned tone_ = 5;
};

struct MandarinPinyinDictionaryEntry {
    std::string text;
    // One pronunciation per Unicode character, in source order.
    std::vector<std::string> pronunciations;
};

enum class MandarinPinyinMatch {
    LongestPhrase,
    // For a caller-segmented word: exact word lookup, otherwise characters only.
    WholeWord,
};

enum class MandarinPinyinReadingKind { Pronunciation, Literal, UnresolvedHan };

struct MandarinPinyinReading {
    std::string text;
    size_t byte_offset = 0;
    MandarinPinyinReadingKind kind = MandarinPinyinReadingKind::Literal;
    std::optional<MandarinPinyinSyllable> syllable;
};

// Immutable, shareable pronunciation dictionary. No model resources, tokenizer,
// sentence normalization, segmentation engine, or learned predictor are implied.
class MandarinPinyinReader {
public:
    explicit MandarinPinyinReader(std::vector<MandarinPinyinDictionaryEntry> entries);

    // Neutral UTF-8 TSV: text<TAB>syllable syllable ... . Blank lines and lines
    // starting with # are ignored. Missing/malformed data throws; no downloads.
    static MandarinPinyinReader from_tsv(std::string_view dictionary);

    // Exact lookup for callers with their own segmentation/polyphone predictor.
    // The returned immutable reading lives as long as this reader or a copy.
    const std::vector<MandarinPinyinSyllable> * lookup(std::string_view text) const;

    // One result per source character; text and byte offsets preserve the input.
    // Unknown Han characters are explicitly marked, never guessed or dropped.
    // Joining/spacing, tone sandhi and phoneme mapping remain caller decisions.
    std::vector<MandarinPinyinReading> resolve_readings(
        std::string_view text, MandarinPinyinMatch matching = MandarinPinyinMatch::LongestPhrase) const;

private:
    struct Data;
    std::shared_ptr<const Data> data_;
};

}  // namespace engine::text
