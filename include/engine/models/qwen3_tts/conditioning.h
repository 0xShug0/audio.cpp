#pragma once

#include "engine/framework/io/text.h"
#include "engine/framework/text/language.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace engine::models::qwen3_tts {

inline std::vector<std::string> codec_languages(const std::unordered_map<std::string, int64_t> & ids) {
    std::vector<std::string> languages{"Auto"};
    for (const auto & entry : ids) languages.push_back(entry.first);
    std::sort(languages.begin() + 1, languages.end());
    return languages;
}

struct CodecCondition {
    std::optional<int32_t> speaker;
    std::vector<int32_t> prefix;
};

template<class Config>
CodecCondition codec_condition(const Config & config, const std::string & hint,
                               const std::string * speaker, const char * model,
                               const text::LanguageMap * aliases = nullptr) {
    CodecCondition result;
    auto language = io::lowercase_ascii(hint);
    if (aliases) {
        if (auto key = aliases->find(language)) language = *key;
    }
    if (speaker) {
        const auto key = io::lowercase_ascii(*speaker);
        const auto id = config.speaker_id.find(key);
        if (id == config.speaker_id.end())
            throw std::runtime_error(std::string(model) + " custom voice unsupported speaker: " + *speaker);
        result.speaker = static_cast<int32_t>(id->second);
        const auto dialect = config.speaker_dialect.find(key);
        if (dialect == config.speaker_dialect.end())
            throw std::runtime_error(std::string(model) + " custom voice missing dialect entry for speaker: " + *speaker);
        if ((language == "chinese" || language == "auto") && dialect->second) language = *dialect->second;
    }
    result.prefix = {static_cast<int32_t>(language == "auto" ? config.codec_nothink_id : config.codec_think_id),
                     static_cast<int32_t>(config.codec_think_bos_id)};
    if (language != "auto") {
        const auto id = config.codec_language_id.find(language);
        if (id == config.codec_language_id.end())
            throw std::runtime_error(std::string(model) + " talker unsupported language: " + hint);
        result.prefix.push_back(static_cast<int32_t>(id->second));
    }
    result.prefix.push_back(static_cast<int32_t>(config.codec_think_eos_id));
    return result;
}

}  // namespace engine::models::qwen3_tts
