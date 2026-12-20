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

// Complete Unicode blocks include unassigned positions.
inline constexpr CodepointRange latin_extended_a_block{0x0100, 0x017F};
inline constexpr CodepointRange ipa_extensions_block{0x0250, 0x02AF};
inline constexpr CodepointRange spacing_modifier_letters_block{0x02B0, 0x02FF};
inline constexpr CodepointRange combining_diacritical_marks_block{0x0300, 0x036F};
inline constexpr CodepointRange greek_and_coptic_block{0x0370, 0x03FF};
inline constexpr CodepointRange cyrillic_block{0x0400, 0x04FF};
inline constexpr CodepointRange arabic_block{0x0600, 0x06FF};
inline constexpr CodepointRange devanagari_block{0x0900, 0x097F};
inline constexpr CodepointRange bengali_block{0x0980, 0x09FF};
inline constexpr CodepointRange gurmukhi_block{0x0A00, 0x0A7F};
inline constexpr CodepointRange thai_block{0x0E00, 0x0E7F};
inline constexpr CodepointRange hangul_jamo_block{0x1100, 0x11FF};
inline constexpr CodepointRange combining_diacritical_marks_extended_block{0x1AB0, 0x1AFF};
inline constexpr CodepointRange combining_diacritical_marks_supplement_block{0x1DC0, 0x1DFF};
inline constexpr CodepointRange latin_extended_additional_block{0x1E00, 0x1EFF};
inline constexpr CodepointRange general_punctuation_block{0x2000, 0x206F};
inline constexpr CodepointRange currency_symbols_block{0x20A0, 0x20CF};
inline constexpr CodepointRange combining_diacritical_marks_for_symbols_block{0x20D0, 0x20FF};
inline constexpr CodepointRange cjk_symbols_and_punctuation_block{0x3000, 0x303F};
inline constexpr CodepointRange hiragana_block{0x3040, 0x309F};
inline constexpr CodepointRange katakana_block{0x30A0, 0x30FF};
inline constexpr CodepointRange katakana_phonetic_extensions_block{0x31F0, 0x31FF};
inline constexpr CodepointRange cjk_extension_a_block{0x3400, 0x4DBF};
inline constexpr CodepointRange cjk_unified_ideographs_block{0x4E00, 0x9FFF};
inline constexpr CodepointRange hangul_jamo_extended_a_block{0xA960, 0xA97F};
inline constexpr CodepointRange hangul_syllables_block{0xAC00, 0xD7AF};
inline constexpr CodepointRange hangul_jamo_extended_b_block{0xD7B0, 0xD7FF};
inline constexpr CodepointRange cjk_compatibility_ideographs_block{0xF900, 0xFAFF};
inline constexpr CodepointRange combining_half_marks_block{0xFE20, 0xFE2F};
inline constexpr CodepointRange cjk_compatibility_forms_block{0xFE30, 0xFE4F};
inline constexpr CodepointRange halfwidth_and_fullwidth_forms_block{0xFF00, 0xFFEF};
inline constexpr CodepointRange cjk_extension_b_block{0x20000, 0x2A6DF};
inline constexpr CodepointRange cjk_extension_c_block{0x2A700, 0x2B73F};
inline constexpr CodepointRange cjk_extension_d_block{0x2B740, 0x2B81F};
inline constexpr CodepointRange cjk_extension_e_block{0x2B820, 0x2CEAF};
inline constexpr CodepointRange cjk_compatibility_ideographs_supplement_block{0x2F800, 0x2FA1F};

// Combined blocks and subsets used by text frontends.
inline constexpr CodepointRange kana{hiragana_block.first, katakana_block.last};
inline constexpr CodepointRange hangul_syllables{0xAC00, 0xD7A3};
inline constexpr CodepointRange fullwidth_digits{0xFF10, 0xFF19};
inline constexpr CodepointRange fullwidth_upper{0xFF21, 0xFF3A};
inline constexpr CodepointRange fullwidth_lower{0xFF41, 0xFF5A};
inline constexpr CodepointRange fullwidth_ascii_graphics{0xFF01, 0xFF5E};
inline constexpr CodepointRange katakana_with_hiragana_offset{0x30A1, 0x30F6};

// Unicode general categories L, N and M.
bool is_unicode_letter(uint32_t cp) noexcept;
bool is_unicode_number(uint32_t cp) noexcept;
bool is_unicode_mark(uint32_t cp) noexcept;

// Unicode general category C includes control, format, surrogate, private-use and unassigned codepoints.
bool is_unicode_other(uint32_t cp) noexcept;

// CJK Unified Ideographs block only, excluding extensions and compatibility forms.
constexpr bool is_cjk_unified_ideograph(uint32_t cp) noexcept {
    return cjk_unified_ideographs_block.contains(cp);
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

// ECMAScript whitespace and line terminators include BOM but exclude NEXT LINE.
constexpr bool is_javascript_whitespace(uint32_t cp) noexcept {
    return cp == 0xFEFF || (cp != 0x85 && is_unicode_whitespace(cp));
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

// Return the first scalar's byte width, or zero for empty or malformed input.
// On failure the output is unchanged, so the caller can apply its recovery policy.
size_t try_decode_first(std::string_view input, char32_t & value) noexcept;

// Boundary access validates only the requested scalar. Empty input throws.
char32_t first_codepoint(std::string_view input);
char32_t last_codepoint(std::string_view input);

struct CodepointSpan {
    size_t start;
    size_t end;
    std::string_view text;
    char32_t codepoint;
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
// Validate the replacement once, when a rule is constructed.
class CodepointReplacement {
public:
    CodepointReplacement(CodepointRange range, std::string replacement);

private:
    CodepointRange range;
    std::string replacement;
    friend std::string replace_codepoints(std::string_view, const std::vector<CodepointReplacement> &);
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
