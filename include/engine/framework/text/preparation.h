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
// UpperFirst uppercases only the first non-whitespace codepoint.
// UpperFirstAscii uppercases only an ASCII a-z at offset zero, before trimming.
enum class LetterCase { Preserve, Lower, Upper, UpperFirst, UpperFirstAscii };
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

// Apply Unicode form, quote separation, whitespace, simple casing and sentence ending in order.
// No language rules, tokenization or persistent resources.
std::string prepare_text(std::string_view text, const PreparationOptions & options);
std::string prepare_text(std::string_view text, LetterCase letter_case = LetterCase::Preserve);

}  // namespace engine::text::normalization
