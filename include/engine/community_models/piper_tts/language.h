#pragma once

#include <string_view>

namespace engine::models::piper_tts {

inline bool accepts_language(std::string_view voice, std::string_view language) {
    return language.empty() || language == voice ||
           (voice == "en" && (language == "en-us" || language == "English"));
}

}  // namespace engine::models::piper_tts
