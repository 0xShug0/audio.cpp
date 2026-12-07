// Reuse the existing source and assertions unchanged, redirecting its public
// normalization calls to the new frontend. This is a compatibility gate, not a
// second copy of golden expectations.
#include "engine/framework/text/text_normalization.h"
#include "engine/framework/text/normalization/languages.h"
#include "engine/framework/debug/trace.h"
#include <chrono>
#include <stdexcept>

namespace engine::text {
std::string frontend_english_numbers(std::string input) {
    normalization::EnglishOptions options;
    options.abbreviations.clear();
    options.money = normalization::EnglishMoneyReading::Decimal;
    options.compounds = normalization::NumericCompounds::SplitPunctuation;
    return normalization::Frontend(normalization::english(options)).normalize(input);
}
std::string frontend_english_text(std::string_view input, const EnglishTextNormalizationOptions & options = {}) {
    normalization::EnglishOptions language;
    language.abbreviations.clear();
    if (!options.spell_numbers) language.numeric_classes = std::vector<normalization::NumericClass>{};
    language.money = normalization::EnglishMoneyReading::Decimal;
    language.compounds = normalization::NumericCompounds::SplitPunctuation;
    language.contractions = options.expand_common_contractions ? normalization::ContractionReading::Expand : normalization::ContractionReading::Preserve;
    language.punctuation = options.index_tts_punctuation ? normalization::PunctuationStyle::Speech : normalization::PunctuationStyle::Preserve;
    language.symbols = options.verbalize_symbols ? normalization::SymbolReading::Verbalize : normalization::SymbolReading::Preserve;
    normalization::Options policy;
    if (options.expand_common_contractions) policy.rules = normalization::RuleSelection::IncludeHeuristics;
    policy.letter_case = options.uppercase_ascii ? normalization::LetterCase::Upper : normalization::LetterCase::Preserve;
    return normalization::Frontend(normalization::english(language), policy).normalize(input);
}
std::string frontend_japanese_text(std::string_view input) {
    normalization::JapaneseOptions language;
    language.numeric_classes = std::vector<normalization::NumericClass>{};
    language.script = normalization::JapaneseScript::Katakana;
    language.punctuation = normalization::PunctuationStyle::Speech;
    return normalization::Frontend(normalization::japanese(language)).normalize(input);
}
}  // namespace engine::text

#define normalize_english_numbers frontend_english_numbers
#define normalize_english_text frontend_english_text
#define normalize_japanese_text frontend_japanese_text
#define main legacy_main
#include "test_text_normalization.cpp"
#undef main
#undef normalize_english_numbers
#undef normalize_english_text
#undef normalize_japanese_text

int main(int, char **) {
    engine::debug::configure_logging({true, std::nullopt});
    const auto start = std::chrono::steady_clock::now();
    int result = legacy_main();
    // Independent option-matrix comparisons supplement the unchanged legacy
    // assertions, which do not exercise number-preserving operation.
    const std::string input = "  What's Dr. Smith's DS4 score at 8:05 on March 3, 2026? 12.5% + 1h 30m _ C++ = 4K.\n";
    for (unsigned mask = 0; mask < 16 && result == 0; ++mask) {
        engine::text::EnglishTextNormalizationOptions options;
        options.spell_numbers = false;
        options.expand_common_contractions = (mask & 1U) != 0;
        options.verbalize_symbols = (mask & 2U) != 0;
        options.index_tts_punctuation = (mask & 4U) != 0;
        options.uppercase_ascii = (mask & 8U) != 0;
        const auto expected = engine::text::normalize_english_text(input, options);
        const auto actual = engine::text::frontend_english_text(input, options);
        if (actual != expected) {
            std::cerr << "number-preserving options " << mask << "\nexpected: " << expected << "\nactual: " << actual << '\n';
            result = 1;
        }
    }
    for (const auto & input : {"こんにちは123人", "2024年10月1日 3.14", "電話012-3456-7890です。", "ju2 wan22 ﾊﾟﾋﾟ123？！", "くゝくゞ"}) {
        const auto expected = engine::text::normalize_japanese_text(input);
        const auto actual = engine::text::frontend_japanese_text(input);
        if (actual != expected) {
            std::cerr << "Japanese cleanup numeric input: " << input << "\nexpected: " << expected << "\nactual: " << actual << '\n';
            result = 1;
        }
    }
    engine::debug::timing_log_scalar("session.wall_ms", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    return result;
}
