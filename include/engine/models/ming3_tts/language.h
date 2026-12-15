#pragma once

#include "engine/framework/text/language.h"

namespace engine::models::ming3_tts {

enum class LanguagePrompt { TTS, Audio };

inline std::string language_instruction(const std::string & hint, LanguagePrompt mode) {
    const auto key = text::language_key(hint);
    if (key.empty()) return {};
    static const auto audio = text::LanguageMap::exact(
        {"ja", "ko", "de", "fr", "es"}, text::LanguageFormat::Name);
    static const auto tts = text::LanguageMap::exact({
        {"zh", "", {"zh-cn", "chinese", "yue", "zh-yue", "cantonese"}}, {"en", "", {"english"}},
        {"ja", "", {"japanese"}}, {"ko", "", {"korean"}}, {"de", "", {"german"}},
        {"fr", "", {"french"}}, {"es", "", {"spanish"}}}, text::LanguageFormat::Name);
    if (mode == LanguagePrompt::Audio) {
        static const auto implicit = text::LanguageMap::exact({
            {"en", "", {"english", "en-us", "en-gb"}}, {"zh", "", {"zh-cn", "chinese"}}});
        if (implicit.find(key)) return {};
    }
    const auto label = (mode == LanguagePrompt::Audio ? audio : tts).find(key);
    return "Target language: " + std::string(label.value_or(hint)) + ".\n";
}

}  // namespace engine::models::ming3_tts
