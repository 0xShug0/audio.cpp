#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace engine::text {

struct SpeechWord {
    std::string form;
    char mark = 0; // trailing clause punctuation
    std::vector<std::string> phones{}; // Empty when pronunciation is pending.
    bool numeric_field = false; // a field in a clock time or range
};

std::vector<SpeechWord> split_speech_words(std::string_view input);

enum class WordSplit {
    Whitespace,             // Python str.split(), retaining original spelling
    AsciiWhitespace,
    JavascriptWhitespace,
    Alphanumeric,           // Separate Han characters, keep apostrophes
    AlphanumericJoinPunctuation, // Remove punctuation within whitespace-delimited runs
};

std::vector<std::string> split_words(std::string_view input, WordSplit mode = WordSplit::Whitespace,
                                     std::u32string_view separators = {});
std::vector<std::u32string> split_words(std::u32string_view input, WordSplit mode = WordSplit::Whitespace,
                                        std::u32string_view separators = {});

// Timed pieces are indivisible. A character tokenizer can provide a timestamp
// for each Han or kana character, a multi-character piece only has one span.
bool is_unspaced_script(char32_t cp) noexcept;
bool is_trailing_punctuation(std::string_view piece) noexcept;

}  // namespace engine::text
