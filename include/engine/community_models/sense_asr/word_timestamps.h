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
    return {piece, decoders::PieceRole::AttachPunctuation};
  }, [&](size_t first, size_t last) {
    const auto start = std::max<int64_t>(0, spans[first].start_frame - prefix_frames);
    const auto end = std::max(start + 1, spans[last].end_frame - prefix_frames);
    return runtime::TimeSpan{sample(start), sample(end)};
  }, decoders::WordBoundary::SpacesAndUnspacedScripts);
  return words;
}

} // namespace engine::community_models::sense_asr
