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

// A stretch where the VAD heard speech and the decoder wrote no word. Its words belong before words[next_word].
struct MissedSpeech {
    size_t next_word = 0;
    runtime::TimeSpan gap;
    std::vector<runtime::SpeechSegment> speech;
};

// Looks between the words of a decoded span, before the first and after the last. Words, speech and span share one
// clock. A gap counts when it holds at least min_speech_samples of speech.
inline std::vector<MissedSpeech> find_missed_speech(
    const std::vector<runtime::WordTimestamp> & words,
    const std::vector<runtime::SpeechSegment> & speech,
    const runtime::TimeSpan & span,
    int64_t min_speech_samples) {
    std::vector<MissedSpeech> missed;
    int64_t from = span.start_sample;
    for (size_t i = 0; i <= words.size(); ++i) {
        const int64_t to = i < words.size() ? words[i].span.start_sample : span.end_sample;
        if (to - from >= min_speech_samples) {
            MissedSpeech candidate{i, {from, to}, {}};
            int64_t heard = 0;
            for (auto segment : speech) {
                segment.span.start_sample = std::max(segment.span.start_sample, from);
                segment.span.end_sample = std::min(segment.span.end_sample, to);
                if (segment.span.start_sample >= segment.span.end_sample) continue;
                heard += segment.span.end_sample - segment.span.start_sample;
                candidate.speech.push_back(std::move(segment));
            }
            if (heard >= min_speech_samples) missed.push_back(std::move(candidate));
        }
        if (i < words.size()) from = std::max(from, words[i].span.end_sample);
    }
    return missed;
}

// Where words[index] begins in the text the words were split from. The text can have spaces the words lack, such as
// the one before a French question mark.
inline size_t word_text_position(
    const std::string & text, const std::vector<runtime::WordTimestamp> & words, size_t index) {
    size_t position = 0;
    for (size_t i = 0; i < index; ++i) {
        for (const char c : words[i].word) {
            if (c == ' ') continue;
            position = std::min(text.find(c, position), text.size());
            if (position < text.size()) ++position;
        }
    }
    return std::min(text.find_first_not_of(' ', position), text.size());
}

}  // namespace engine::community_models::parakeet_tdt
