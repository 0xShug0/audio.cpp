#pragma once

#include "engine/framework/io/json.h"
#include "engine/framework/text/language.h"

namespace engine::models::qwen3_asr {

inline const auto prompt_languages = text::LanguageMap::exact({
    "zh", "en", "yue", "ar", "de", "fr", "es", "pt", "id", "it", "ko", "ru", "th", "vi", "ja",
    "tr", "hi", "ms", "nl", "sv", "da", "fi", "pl", "cs", "fil", "fa", "el", "ro", "hu", "mk"},
    text::LanguageFormat::Name);

inline std::vector<std::string> supported_languages(const io::json::Value & root) {
    std::vector<std::string> out{"Auto"};
    const auto * languages = root.find("support_languages");
    if (languages && languages->is_array()) {
        for (const auto & language : languages->as_array()) out.push_back(language.as_string());
    } else {
        for (const auto & code : prompt_languages.tags()) out.push_back(prompt_languages.resolve(code));
    }
    return out;
}

}  // namespace engine::models::qwen3_asr
