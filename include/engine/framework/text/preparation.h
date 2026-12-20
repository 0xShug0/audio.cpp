#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace engine::text::normalization {

enum class UnicodeForm { Preserve, NFC, NFD, NFKC, NFKD };
std::string normalize_unicode(std::string_view text, UnicodeForm form);

// Collapse trims both edges. CollapseWithoutTrim keeps one space per run, including at the edges.
// CollapseBreaks preserves plain-space runs, including at document edges, but
// replaces an entire whitespace run containing any non-space character by one space.
enum class Whitespace { Preserve, Collapse, PreserveLines, CollapseBreaks, Trim, CollapseWithoutTrim, TrimEnd };
// UppercaseFirstChar applies full uppercase to a lowercase character at offset zero, before trimming.
enum class LetterCase { Preserve, Lower, Upper, UppercaseFirstChar };
// Space separates quoted text while retaining ASCII apostrophes in contractions.
enum class Quotes { Preserve, Ascii, Space };

struct TerminalPunctuation {
    std::string append;
    std::vector<std::string> accepted;

    void validate() const;
    void apply(std::string & text) const;
};

struct PreparationOptions {
    UnicodeForm unicode = UnicodeForm::NFC;
    Whitespace whitespace = Whitespace::Collapse;
    LetterCase letter_case = LetterCase::Preserve;
    Quotes quotes = Quotes::Preserve;
    std::optional<TerminalPunctuation> terminal = std::nullopt;
};

// Byte offset after the last non-space character in valid UTF-8, or zero for blank text.
size_t trimmed_end(std::string_view text);
// Same initial casing as UppercaseFirstChar for an already decoded scalar.
std::u32string uppercase_initial(char32_t cp);

// Apply Unicode form, quote separation, whitespace, simple casing and sentence ending in order.
// No language rules, tokenization or persistent resources.
std::string prepare_text(std::string_view text, const PreparationOptions & options);
std::string prepare_text(std::string_view text, LetterCase letter_case = LetterCase::Preserve);

}  // namespace engine::text::normalization
