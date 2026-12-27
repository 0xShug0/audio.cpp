#pragma once

#include "engine/framework/decoders/word_timestamps.h"
#include "engine/framework/runtime/session.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace engine::community_models::parakeet_tdt {

struct TimestampPiece {
    std::string text;
    int64_t start_sample;
    int64_t duration_samples;
    bool punctuation;
};

// Phonon's word policy: preserve a bare word marker's timing, attach standalone
// punctuation, and use the last token's actual duration (which may be zero).
// Unicode punctuation classification is supplied by the converted tokenizer
// metadata, rather than applying a platform-dependent C locale to UTF-8 bytes.
inline std::vector<runtime::WordTimestamp> token_duration_word_timestamps(
    const std::vector<TimestampPiece> & pieces, int64_t audio_end_sample,
    std::vector<size_t> * word_piece_ends = nullptr) {
    std::vector<runtime::WordTimestamp> words;
    decoders::append_word_timestamps(words, pieces.size(), [&](size_t i) {
        return decoders::WordPiece{pieces[i].text, pieces[i].punctuation
            ? decoders::PieceRole::TrailingPunctuation : decoders::PieceRole::Speech};
    }, [&](size_t first, size_t last) {
        const auto start = pieces[first].start_sample;
        const auto end = pieces[last].start_sample + pieces[last].duration_samples;
        return runtime::TimeSpan{start, std::max(start, std::min(end, audio_end_sample))};
    }, decoders::WordBoundary::Spaces, decoders::MarkerTiming::IncludeInNextWord, word_piece_ends);
    return words;
}

}  // namespace engine::community_models::parakeet_tdt
