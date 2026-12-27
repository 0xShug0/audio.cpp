#pragma once

#include "engine/framework/decoders/word_timestamps.h"
#include "engine/community_models/sense_asr/types.h"
#include "engine/framework/decoders/ctc_host_decoder.h"
#include "engine/framework/runtime/session.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

// Word timestamps from SenseVoice's CTC token spans.
namespace engine::community_models::sense_asr {

// Punctuation carries no timing of its own; it joins the preceding word.
inline bool punctuation(uint32_t cp) {
  return (cp >= 0x21 && cp <= 0x2F) || (cp >= 0x3A && cp <= 0x40) ||
         (cp >= 0x5B && cp <= 0x60) || (cp >= 0x7B && cp <= 0x7E) ||
         (cp >= 0x2010 && cp <= 0x205E) || // General Punctuation
         text::cjk_symbols_and_punctuation_block.contains(cp) ||
         (cp >= 0xFF01 && cp <= 0xFF0F) || (cp >= 0xFF1A && cp <= 0xFF20) ||
         (cp >= 0xFF3B && cp <= 0xFF40) || (cp >= 0xFF5B && cp <= 0xFF65);
}

inline std::vector<runtime::WordTimestamp> word_timestamps(
    const std::vector<decoders::CtcTokenSpan> &spans,
    const std::vector<std::string> &vocab, int64_t prefix_frames,
    double samples_per_frame, int64_t total_samples) {
  const auto sample = [&](int64_t frame) {
    return std::min<int64_t>(total_samples, std::llround(frame * samples_per_frame));
  };
  std::vector<runtime::WordTimestamp> words;
  words.reserve(spans.size());
  decoders::append_word_timestamps(words, spans.size(), [&](size_t i) -> decoders::WordPiece {
    const auto id = spans[i].id;
    if (id < 0 || static_cast<size_t>(id) >= vocab.size()) return {};
    const auto &piece = vocab[id];
    if (piece.compare(0, 2, "<|") == 0) return {};
    std::string_view value = piece;
    while (value.substr(0, 3) == "▁") value.remove_prefix(3);
    char32_t cp = 0;
    if (text::try_decode_first(value, cp) && (punctuation(cp) ||
        (cp > 127 && !text::is_unspaced_script(cp) && text::is_trailing_punctuation(value)))) {
      return {piece, decoders::PieceRole::UntimedPunctuation};
    }
    return {piece};
  }, [&](size_t first, size_t last) {
    const auto start = std::max<int64_t>(0, spans[first].start_frame - prefix_frames);
    const auto end = std::max(start + 1, spans[last].end_frame - prefix_frames);
    return runtime::TimeSpan{sample(start), sample(end)};
  }, decoders::WordBoundary::SpacesAndUnspacedScripts);
  return words;
}

} // namespace engine::community_models::sense_asr
