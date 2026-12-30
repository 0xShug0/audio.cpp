#pragma once

#include <string>

namespace engine::community_models::soprano_tts {

// Soprano applies its ASCII transliteration and line boundaries before shared
// English normalization, then filters the result to the checkpoint alphabet.
std::string clean_soprano_text(const std::string & text);

}  // namespace engine::community_models::soprano_tts
