#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace engine::text::normalization {

enum class UnicodeForm { Preserve, NFC, NFD, NFKC, NFKD };
std::string normalize_unicode(std::string_view text, UnicodeForm form);

// CollapseBreaks preserves plain-space runs, including at document edges, but
// replaces an entire whitespace run containing any non-space character by one space.
enum class Whitespace { Preserve, Collapse, PreserveLines, CollapseBreaks, Trim };
// UpperFirst uppercases only the first non-whitespace codepoint.
enum class LetterCase { Preserve, Lower, Upper, UpperFirst };
enum class Quotes { Preserve, Ascii };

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
    std::optional<TerminalPunctuation> terminal;
    Quotes quotes = Quotes::Preserve;
};

// Apply Unicode form, whitespace, simple casing, quotes and sentence ending in order.
// No language rules, tokenization or persistent resources.
std::string prepare_text(std::string_view text, const PreparationOptions & options);
std::string prepare_text(std::string_view text, LetterCase letter_case = LetterCase::Preserve);

}  // namespace engine::text::normalization
