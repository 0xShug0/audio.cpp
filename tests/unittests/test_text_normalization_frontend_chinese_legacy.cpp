// The legacy Chinese corpus is included unchanged; only its normalizer call is
// redirected to the extension. No expected reading is copied or weakened.
#include "engine/framework/text/chinese_normalization.h"
#include "engine/framework/text/normalization/languages.h"
#include "engine/framework/debug/trace.h"
#include <chrono>
#include <cstdlib>
#include <stdexcept>

namespace engine::text {
std::string frontend_chinese_text(std::string_view input, ChineseTextNormalizationTarget target = ChineseTextNormalizationTarget::IndexTTS) {
    if (target != ChineseTextNormalizationTarget::IndexTTS) throw std::invalid_argument("unknown Chinese normalization target");
    normalization::ChineseOptions language;
    language.punctuation = normalization::PunctuationStyle::Speech;
    language.pinyin = normalization::PinyinStyle::CanonicalV;
    normalization::Options options;
    options.unicode = normalization::UnicodeForm::Preserve;
    options.whitespace = normalization::Whitespace::Preserve;
    options.rules = normalization::RuleSelection::IncludeHeuristics;
    return normalization::Frontend(normalization::chinese(language), options).normalize(input);
}
}  // namespace engine::text

#define normalize_chinese_text frontend_chinese_text
#define main legacy_main
#include "test_chinese_normalization.cpp"
#undef main
#undef normalize_chinese_text

namespace {
std::chrono::steady_clock::time_point started;
void log_duration() {
    engine::debug::timing_log_scalar("session.wall_ms", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
}
}
int main(int, char **) {
    engine::debug::configure_logging({true, std::nullopt});
    started = std::chrono::steady_clock::now();
    std::atexit(log_duration);
    return legacy_main();
}
