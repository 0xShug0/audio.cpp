#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace engine::community_models::mesm_tts {

// Reference frontend semantics from Paradee's tts.py and the misaki espeak
// fallback, pinned to the mesm-tts 115-symbol vocabulary. The pieces are pure
// so they can be unit-tested without an espeak-ng installation; the session
// pairs split_sentences() with engine::audio::EspeakPhonemizer and folds the
// IPA through fold_espeak_to_mesm() before chunk_phonemes().

// Splits text into sentences the way Paradee tts.py's _sentences does: after
// .!?… followed by whitespace, after the Hindi danda, or at newline runs.
// Surrounding whitespace is stripped and empty pieces dropped.
std::vector<std::string> split_sentences(std::string_view text);

// Folds espeak-ng IPA into the misaki/Kokoro alphabet the vocabulary was built
// from: the espeak-fallback E2M map (diphthong ties, affricates, palatal
// glides, syllabic marks), the American-English adjustments and tie removal.
// Characters still outside the vocabulary are dropped later by phoneme_ids().
std::string fold_espeak_to_mesm(std::string ipa);

// Cuts a phoneme string into chunks of at most max_chars code points, breaking
// at the last space that fits, mirroring tts.py's _chunks. The text side has
// 512 positions and the reference reserves two pad ids, so max_chars is 510.
std::vector<std::string> chunk_phonemes(std::string_view phonemes, std::size_t max_chars);

}  // namespace engine::community_models::mesm_tts