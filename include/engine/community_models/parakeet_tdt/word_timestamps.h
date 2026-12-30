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

// Which parts of a gap to decode once more: its speech, cut at pauses longer than max_pause_samples, with some of the
// gap around it. A part shorter than min_samples has too little context, and one longer than max_samples would repeat
// the decode that wrote nothing. Both are left out.
inline std::vector<runtime::TimeSpan> plan_missed_speech_retries(
    const MissedSpeech & missed,
    int64_t max_pause_samples,
    int64_t padding_samples,
    int64_t min_samples,
    int64_t max_samples) {
    std::vector<runtime::TimeSpan> parts;
    for (const auto & segment : missed.speech) {
        if (!parts.empty() && segment.span.start_sample - parts.back().end_sample <= max_pause_samples) {
            parts.back().end_sample = std::max(parts.back().end_sample, segment.span.end_sample);
        } else {
            parts.push_back(segment.span);
        }
    }
    for (auto & part : parts) {
        part.start_sample = std::max(part.start_sample - padding_samples, missed.gap.start_sample);
        part.end_sample = std::min(part.end_sample + padding_samples, missed.gap.end_sample);
    }
    parts.erase(std::remove_if(parts.begin(), parts.end(), [&](const runtime::TimeSpan & part) {
        const int64_t samples = part.end_sample - part.start_sample;
        return samples < min_samples || samples > max_samples;
    }), parts.end());
    return parts;
}

// With little context the decoder can invent words. It then writes a single word for seconds of speech, or many tokens
// on one encoder frame. token_frames holds the frame of each token, in order.
inline bool is_reliable_retry(size_t word_count, const std::vector<int32_t> & token_frames) {
    constexpr size_t kMinWords = 2;
    constexpr size_t kMaxTokensPerFrame = 3;
    if (word_count < kMinWords) return false;
    for (size_t i = kMaxTokensPerFrame; i < token_frames.size(); ++i) {
        if (token_frames[i] == token_frames[i - kMaxTokensPerFrame]) return false;
    }
    return true;
}

// A last token can have no duration, and several words can start on one frame. Gives every word a length without
// letting it reach into the next one or past the end of the audio: words that start together share the frame.
inline void separate_words(
    std::vector<runtime::WordTimestamp> & words, int64_t samples_per_frame, int64_t audio_end_sample) {
    for (size_t first = 0; first < words.size();) {
        const int64_t start = words[first].span.start_sample;
        size_t next = first + 1;
        while (next < words.size() && words[next].span.start_sample == start) ++next;
        const auto count = static_cast<int64_t>(next - first);
        int64_t end = std::max(words[next - 1].span.end_sample, start + samples_per_frame);
        end = std::max(start, std::min(end, next < words.size() ? words[next].span.start_sample : audio_end_sample));
        const int64_t share = std::min(samples_per_frame, end - start);
        for (int64_t i = 0; i < count; ++i) {
            words[first + static_cast<size_t>(i)].span = {start + share * i / count, start + share * (i + 1) / count};
        }
        words[next - 1].span.end_sample = end;
        first = next;
    }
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
