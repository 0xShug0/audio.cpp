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

// Splits text into sentences the way tts.py's _sentences does (after .!?… +
// whitespace, the Hindi danda, or newline runs), stripped and non-empty only.
std::vector<std::string> split_sentences(std::string_view text);

// Folds espeak-ng IPA into the misaki/Kokoro alphabet the vocabulary was built
// from (espeak-fallback E2M map, American adjustments); symbols still outside
// the vocabulary are dropped later by phoneme_ids().
std::string fold_espeak_to_mesm(std::string ipa);

// Cuts a phoneme string into chunks of at most max_chars code points at the
// last fitting space (tts.py's _chunks); the text side's 512-position window
// minus two pads makes 510 the reference cap.
std::vector<std::string> chunk_phonemes(std::string_view phonemes, std::size_t max_chars);

}  // namespace engine::community_models::mesm_tts