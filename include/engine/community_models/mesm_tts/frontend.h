#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace engine::community_models::mesm_tts {

// Reference frontend semantics from Paradee's tts.py and the misaki espeak
// fallback, pinned to the mesm-tts 115-symbol vocabulary. The pieces are pure
// so they are unit-testable without an espeak-ng installation; the session
// pairs them with engine::audio::EspeakPhonemizer.

// Upstream English sentence boundaries preserve titles and initials.
std::vector<std::string> split_sentences(std::string_view text);

// Folds espeak-ng IPA into the misaki/Kokoro alphabet the vocabulary was built
// from (espeak-fallback E2M map, American adjustments); symbols still outside
// the vocabulary are dropped later by phoneme_ids().
std::string fold_espeak_to_mesm(std::string ipa);

// Prefer a clause break, then a space, then a hard codepoint limit.
std::vector<std::string> chunk_phonemes(std::string_view phonemes, std::size_t max_chars);

}  // namespace engine::community_models::mesm_tts