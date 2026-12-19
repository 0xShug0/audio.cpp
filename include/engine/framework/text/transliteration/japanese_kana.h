#pragma once

#include <string>
#include <string_view>

namespace engine::text {

struct KanaOptions {
    bool pass_romaji = false;
    bool use_obsolete_kana = false;
    bool convert_long_vowel_mark = true;
    bool ime_mode = false;
};

// Mixed-case romaji uses katakana for uppercase morae and hiragana otherwise.
std::string romaji_to_kana(std::string_view input, KanaOptions options = {});
std::string to_hiragana(std::string_view input, KanaOptions options = {});
std::string to_katakana(std::string_view input, KanaOptions options = {});
// Hepburn-style transliteration. Kanji and existing Latin text pass through.
std::string kana_to_romaji(std::string_view input, bool uppercase_katakana = false);

} // namespace engine::text
