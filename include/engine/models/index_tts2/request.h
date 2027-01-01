#pragma once

#include "engine/framework/runtime/session.h"
#include "engine/models/index_tts2/types.h"

#include <optional>
#include <string>
#include <unordered_map>

namespace engine::models::index_tts2 {

// Normalizes the "language" request option (v2.5): trims, lowercases, and maps
// "auto" to an empty string (tokenizer-side language inference).
std::string normalize_index_tts2_language(const std::string & value);

// Resolves the effective "language" setting from request options and optional
// transcript metadata, giving options["language"] precedence over
// text_input->language and normalizing "auto" to an empty string.
std::string resolve_index_tts2_language(
    const std::unordered_map<std::string, std::string> & options,
    const std::optional<runtime::Transcript> & text_input);

IndexTTS2Request parse_index_tts2_request(const runtime::TaskRequest & request);

}  // namespace engine::models::index_tts2
