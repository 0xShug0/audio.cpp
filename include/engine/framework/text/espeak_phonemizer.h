#pragma once

#include "engine/framework/text/word_segmentation.h"

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace engine::audio {

enum class EspeakIpa { Plain, Tied };

enum class EspeakSpacing { Preserve, SeparateFollowing };

enum class EspeakPunctuation {
    // Keep marks listed in EspeakOptions::punctuation and, by default, their surrounding spaces.
    PreserveInput,
    // Restore punctuation only at clause boundaries. Leave decimal points and other internal marks to eSpeak.
    // Add a space after commas, colons and semicolons. Join sentences without an extra space.
    RestoreClauseTerminators,
};

struct EspeakOptions {
    std::string_view punctuation;  // UTF-8 marks to preserve with their surrounding whitespace.
    EspeakIpa ipa = EspeakIpa::Plain;
    bool remove_language_flags = true;
    char32_t tie = U'\u0361';
    EspeakSpacing spacing = EspeakSpacing::Preserve;
    std::string_view attached_initial_marks{};
    // A phone separator also delimits preserved punctuation as individual tokens.
    std::string_view phone_separator{};
    std::string_view word_separator = " ";
    bool keep_stress = true;
    EspeakPunctuation punctuation_mode = EspeakPunctuation::PreserveInput;
};

// Convert IPA syllabic consonants to the Misaki alphabet after model-specific substitutions.
std::string syllabic_to_schwa(std::string ipa);

enum class EspeakWordMode { Contextual, Individual };

class EspeakPhonemizer {
public:
    // data_directory accepts espeak-ng-data itself or an eSpeak data package.
    // Empty paths use static/executable-local or dynamic/system defaults.
    // Voices are tried in order.
    EspeakPhonemizer(std::filesystem::path library,
                     std::filesystem::path data_directory,
                     std::vector<std::string> voices);
    std::string phonemize(const std::string & text, int phonemes_mode,
                          const std::string & clause_separator = " ") const;
    // Return word-separated IPA. Text normalization and vocabulary mapping stay with the caller.
    std::string phonemize(const std::string & text, const EspeakOptions & options) const;
    // Keep supplied phones. Read unresolved words in context up to punctuation
    // or an existing pronunciation, or independently for dictionary fallback.
    std::vector<text::SpeechWord> phonemize_words(
        std::vector<text::SpeechWord> words, size_t max_phones,
        EspeakWordMode mode = EspeakWordMode::Contextual) const;
private:
    std::filesystem::path library_;
    std::filesystem::path data_;
    std::vector<std::string> voices_;
};

} // namespace engine::audio
