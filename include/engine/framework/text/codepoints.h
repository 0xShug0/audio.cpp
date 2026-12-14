#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace engine::text {

struct CodepointRange {
    uint32_t first;
    uint32_t last;

    constexpr bool contains(uint32_t cp) const noexcept {
        return cp >= first && cp <= last;
    }
};

inline constexpr CodepointRange ascii_digits{'0', '9'};
inline constexpr CodepointRange ascii_upper{'A', 'Z'};
inline constexpr CodepointRange ascii_lower{'a', 'z'};
// Inclusive blocks, including punctuation and unassigned positions within each block.
inline constexpr CodepointRange hiragana{0x3040, 0x309F};
inline constexpr CodepointRange katakana{0x30A0, 0x30FF};
inline constexpr CodepointRange kana{hiragana.first, katakana.last};
inline constexpr CodepointRange cjk_extension_a{0x3400, 0x4DBF};
inline constexpr CodepointRange cjk_unified_ideographs{0x4E00, 0x9FFF};
inline constexpr CodepointRange cjk_compatibility_ideographs{0xF900, 0xFAFF};
inline constexpr CodepointRange hangul_syllables{0xAC00, 0xD7A3};

// CJK Unified Ideographs block only, excluding extensions and compatibility forms.
constexpr bool is_cjk_unified_ideograph(uint32_t cp) noexcept {
    return cjk_unified_ideographs.contains(cp);
}

constexpr bool is_ascii_alpha(uint32_t cp) noexcept {
    return ascii_upper.contains(cp) || ascii_lower.contains(cp);
}

constexpr bool is_ascii_digit(uint32_t cp) noexcept {
    return ascii_digits.contains(cp);
}

constexpr bool is_ascii_alnum(uint32_t cp) noexcept {
    return is_ascii_alpha(cp) || is_ascii_digit(cp);
}

constexpr bool is_unicode_whitespace(uint32_t cp) noexcept {
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 ||
        cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
        cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

// Python str.isspace() also recognizes the four ASCII separators U+001C through U+001F.
constexpr bool is_extended_whitespace(uint32_t cp) noexcept {
    return is_unicode_whitespace(cp) || (cp >= 0x1C && cp <= 0x1F);
}

enum class CodepointFilter { Include, Exclude };
enum class CodepointMatch { Any, SingleRange };

struct CodepointMatchOptions {
    std::vector<CodepointRange> ranges;
    CodepointMatch match = CodepointMatch::Any;
};

// Separate each selected character from surrounding runs with one ASCII space.
// Trim run edges; preserve whitespace inside runs. Casing applies to runs only.
enum class CodepointRunCase { Preserve, AsciiUpper };
struct CodepointSpacingOptions {
    std::vector<CodepointRange> separate;
    CodepointRunCase run_case = CodepointRunCase::Preserve;
};

// Keep delimiters at the end of each segment. Split oversized segments at
// character boundaries using the caller's existing tokenizer to measure size.
// An indivisible character is retained even if it exceeds the budget.
struct CodepointSplitOptions {
    std::u32string delimiters;
    int64_t budget;
    std::function<int64_t(const std::string &)> measure;
};

// Boundary access validates only the requested scalar. Empty input throws.
char32_t first_codepoint(std::string_view input);
char32_t last_codepoint(std::string_view input);

struct CodepointSpan {
    size_t start;
    size_t end;
    std::string_view text;
};

// Stateless UTF-8 processing backed by utf8proc. High-level operations return
// final decisions, text or segments; bulk conversions serve numeric grammars.
// By default, operations validate the complete input and throw std::invalid_argument
// with the offending byte offset on malformed UTF-8. Empty input does not match.
// SingleRange requires every character to lie in the same configured range.
bool process_codepoints(std::string_view input, const CodepointMatchOptions & options);
// Split into complete UTF-8 characters without changing their bytes. With a
// nonempty range set, return no pieces unless every character is in its union.
// Validate the entire input even when it does not match the requested ranges.
std::vector<std::string> split_codepoints(
    std::string_view input, const std::vector<CodepointRange> & ranges = {});
// Half-open byte offsets and borrowed views. The input must outlive the spans.
std::vector<CodepointSpan> codepoint_spans(std::string_view input);
// Consume complete UTF-8 characters, replacing malformed maximal subparts with
// U+FFFD. An incomplete trailing character remains in bytes for the next update.
std::string consume_utf8_prefix(std::string & bytes);

// For a complete decode, replace malformed UTF-8 including an incomplete tail with U+FFFD.
std::string repair_utf8(std::string_view input);

// LeadingBytes counts non-continuation bytes without validation. Use for known
// valid text or approximate diagnostic counts.
enum class CodepointCountMode { Strict, LeadingBytes };
size_t count_codepoints(std::string_view input, CodepointCountMode mode = CodepointCountMode::Strict);
// Count independent range unions while validating UTF-8 in one pass, without
// allocating a decoded sequence. Uses the same grouping rules as decoded input.
std::vector<size_t> count_codepoints(std::string_view input,
    const std::vector<std::vector<CodepointRange>> & groups);
// Count an already decoded sequence against independent range unions in one pass.
// Overlapping ranges within a group count a scalar once; an empty group counts none.
// Reject invalid Unicode scalars without re-encoding or normalizing the input.
std::vector<size_t> count_codepoints(std::u32string_view input,
    const std::vector<std::vector<CodepointRange>> & groups);
// Count non-overlapping occurrences of configured decoded character sequences.
// At each position consume the longest match, independent of pattern order.
// Empty pattern lists count zero; empty patterns and invalid scalars are errors.
size_t count_codepoint_sequences(std::u32string_view input,
    const std::vector<std::u32string_view> & sequences);
struct CodepointReplacement {
    CodepointRange range;
    std::string replacement;
};

// First matching range wins. Empty replacements delete. Inserted text is never rescanned.
std::string replace_codepoints(std::string_view input, const std::vector<CodepointReplacement> & rules);

// Keep or exclude the union of ranges in input order. Empty ranges match nothing.
// Validate the entire input, including excluded text.
std::u32string filter_codepoints(std::string_view input,
    const std::vector<CodepointRange> & ranges, CodepointFilter mode = CodepointFilter::Include);
// Bulk conversion for grammars that operate on numeric Unicode sequences.
// Preserve scalar order, NUL and combining marks; do not normalize text.
// Both directions reject invalid Unicode scalars.
std::u32string utf8_to_utf32(std::string_view input);
std::string utf32_to_utf8(std::u32string_view input);
// Numeric-vector form for existing normalization APIs.
std::vector<uint32_t> decode_codepoints(std::string_view input);
std::string encode_codepoints(const std::vector<uint32_t> & input);
// Return a character-indexed slice of already split text; no UTF-8 redecoding.
// Throws std::out_of_range when the requested span is outside the pieces.
std::string slice_codepoints(const std::vector<std::string> & pieces, size_t first, size_t count);
std::string process_codepoints(std::string_view input, const CodepointSpacingOptions & options);
std::vector<std::string> process_codepoints(std::string_view input, const CodepointSplitOptions & options);

}  // namespace engine::text
