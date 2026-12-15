#pragma once

#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session.h"

namespace engine::runtime {

inline std::optional<std::string> voice_language(const std::optional<VoiceCondition> & voice) {
    return voice && voice->style ? voice->style->language : std::nullopt;
}

inline std::optional<std::string> text_language(const std::optional<Transcript> & text) {
    if (!text || text->language.empty()) return std::nullopt;
    return text->language;
}

inline std::optional<std::string> option_or_text_language(
    const std::unordered_map<std::string, std::string> & options, const std::optional<Transcript> & text) {
    if (auto hint = find_option(options, {"language"})) return hint;
    return text_language(text);
}

inline std::optional<std::string> request_language(
    const std::optional<Transcript> & text, const std::optional<VoiceCondition> & voice,
    const std::unordered_map<std::string, std::string> & options) {
    if (auto hint = text_language(text)) return hint;
    if (auto hint = voice_language(voice); hint && !hint->empty()) return hint;
    return find_option(options, {"language"});
}

// Script conversion honors an explicit empty style and the legacy lang alias.
inline std::optional<std::string> script_language(const TaskRequest & request) {
    if (auto hint = text_language(request.text_input)) return hint;
    if (auto hint = voice_language(request.voice)) return hint;
    return find_option(request.options, {"language", "lang"});
}

}  // namespace engine::runtime
