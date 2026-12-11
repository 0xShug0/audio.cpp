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
};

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

// Stateless UTF-8 processing backed by utf8proc. Return final decisions, text
// or segments; no decoded-character collection or borrowed storage escapes.
// All overloads validate the complete input and throw std::invalid_argument
// with the offending byte offset on malformed UTF-8. Empty input does not match.
// SingleRange requires every character to lie in the same configured range.
bool process_codepoints(std::string_view input, const CodepointMatchOptions & options);
// Split into complete UTF-8 characters without changing their bytes. With a
// nonempty range set, return no pieces unless every character is in its union.
// Validate the entire input even when it does not match the requested ranges.
std::vector<std::string> split_codepoints(
    std::string_view input, const std::vector<CodepointRange> & ranges = {});
// Count validated Unicode scalars without allocating character strings.
size_t count_codepoints(std::string_view input);
// Return a character-indexed slice of already split text; no UTF-8 redecoding.
// Throws std::out_of_range when the requested span is outside the pieces.
std::string slice_codepoints(const std::vector<std::string> & pieces, size_t first, size_t count);
std::string process_codepoints(std::string_view input, const CodepointSpacingOptions & options);
std::vector<std::string> process_codepoints(std::string_view input, const CodepointSplitOptions & options);

}  // namespace engine::text
