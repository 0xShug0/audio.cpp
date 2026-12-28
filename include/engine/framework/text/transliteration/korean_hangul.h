#pragma once

#include <string>
#include <string_view>

namespace engine::text {

enum class HangulJamoForm { Conjoining, Compatibility };

// Decompose modern syllables; preserve other text and whitespace. Existing
// modern conjoining Jamo are also mapped when Compatibility is requested.
std::string hangul_to_jamo(std::string_view text,
                           HangulJamoForm form = HangulJamoForm::Conjoining);

// Vocabulary offsets indexed by Unicode L, V and T indices. T=0 is omitted.
// Standalone Jamo and non-Hangul codepoints pass through unchanged.
struct JamoOffsets {
    int initial, vowel, final;
};
std::string hangul_to_jamo(std::u32string_view text, JamoOffsets offsets);

// Academic transliteration used by hangul-romanize/XTTS. Accepts composed and
// canonically decomposed modern syllables. Not a pronunciation/G2P engine.
// Non-syllabic text (including isolated/archaic Jamo) is preserved literally.
// Both functions throw std::invalid_argument for malformed UTF-8.
std::string hangul_to_latin(std::string_view text);

} // namespace engine::text
