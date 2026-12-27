#pragma once

#include "engine/framework/decoders/word_timestamps.h"
#include "engine/community_models/granite5asr/encoder.h"
#include "engine/framework/decoders/ctc_host_decoder.h"
#include "engine/framework/runtime/session.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace engine::community_models::granite5asr {

struct CtcPiece {
    int32_t id = 0;
    int64_t start_frame = 0;
    int64_t end_frame = 0;
    double log_prob_sum = 0.0;
    int64_t frames = 0;
};

// A collapsed piece whose single-id text is already decoded.
struct DecodedCtcPiece {
    std::string text;
    int64_t start_frame = 0;
    int64_t end_frame = 0;
    double log_prob_sum = 0.0;
    int64_t frames = 0;
};

inline void accumulate_piece_confidence(CtcPiece & piece, const std::vector<CtcArgmaxFrame> & frames) {
    piece.frames = 0;
    piece.log_prob_sum = 0.0;
    if (piece.end_frame <= piece.start_frame) {
        return;
    }
    for (int64_t frame = piece.start_frame; frame < piece.end_frame; ++frame) {
        float probability = frames[static_cast<size_t>(frame)].probability;
        if (!(probability > 0.f)) {
            piece.frames = 0;
            piece.log_prob_sum = -std::numeric_limits<double>::infinity();
            return;
        }
        if (probability > 1.f) {
            probability = 1.f;
        }
        piece.log_prob_sum += std::log(static_cast<double>(probability));
        ++piece.frames;
    }
}

// Greedy CTC collapse that keeps the frame span of each emitted token.
// Blanks and repeated labels are removed, and a token's end frame is the first
// frame of the next distinct label, so word bounds come from the encoder clock.
// Confidence is the geometric mean of the greedy-class probability on the
// non-blank frames of that token. Trailing blanks are not part of the score.
inline std::vector<CtcPiece> ctc_greedy_pieces(
    const std::vector<CtcArgmaxFrame> & frames,
    int64_t blank_id) {
    std::vector<int32_t> ids;
    ids.reserve(frames.size());
    for (const auto & frame : frames) {
        ids.push_back(frame.id);
    }
    const auto spans = decoders::CtcHostDecoder(static_cast<int32_t>(blank_id)).decode(ids);
    std::vector<CtcPiece> pieces;
    pieces.reserve(spans.size());
    for (const auto & span : spans) {
        pieces.push_back(CtcPiece{span.id, span.start_frame, span.end_frame, 0.0, 0});
        accumulate_piece_confidence(pieces.back(), frames);
    }
    return pieces;
}

inline int64_t samples_per_ctc_frame(const Granite5ASRConfig & config) {
    int64_t factor = std::max<int64_t>(1, config.frontend.hop_length);
    factor *= std::max<int64_t>(1, config.frontend.stack_factor);
    int64_t subsample = 1;
    for (size_t i = 0; i < config.encoder.subsample_layers.size(); ++i) {
        subsample *= 2;
    }
    return std::max<int64_t>(1, factor * subsample);
}

// The frontend resamples to the model rate, so frame indexes count model-rate
// samples. Word spans are reported in samples of the input buffer.
// Streaming audio is resampled to 16 kHz before the encoder. Word indexes from
// that buffer are converted onto the sample rate of the audio that was streamed.
inline int64_t scale_sample_to_rate(int64_t sample, int64_t from_rate, int64_t to_rate) {
    if (sample <= 0 || from_rate <= 0 || to_rate <= 0 || from_rate == to_rate) {
        return std::max<int64_t>(sample, 0);
    }
    return static_cast<int64_t>(std::llround(
        static_cast<double>(sample) * static_cast<double>(to_rate) /
        static_cast<double>(from_rate)));
}

// The multilingual checkpoint's tokenizer carries Parakeet language tags.
// Only the languages the model was trained to transcribe count. The English-only
// checkpoint has none of these tokens, so this returns empty for it.
inline std::string language_code_from_token(const std::string & token) {
    if (token.size() < 5 || token.front() != '<' || token.back() != '>') {
        return {};
    }
    const std::string code = token.substr(2, token.size() - 4);
    if (code == "en" || code == "fr" || code == "de" || code == "es" ||
        code == "pt" || code == "it" || code == "ja") {
        return code;
    }
    return {};
}

inline int64_t ctc_frame_to_input_sample(
    int64_t frame,
    int64_t samples_per_frame,
    int64_t model_sample_rate,
    int64_t input_sample_rate) {
    const int64_t model_sample = frame * samples_per_frame;
    if (model_sample_rate <= 0 || input_sample_rate <= 0 || model_sample_rate == input_sample_rate) {
        return model_sample;
    }
    return static_cast<int64_t>(std::llround(
        static_cast<double>(model_sample) * static_cast<double>(input_sample_rate) /
        static_cast<double>(model_sample_rate)));
}

inline bool leading_symbol(uint32_t code) {
    if (code == '"' || code == '$' || code == '(' || code == '[' || code == '{') {
        return true;
    }
    if (code == 0x00A3 || code == 0x00A5 || code == 0x00AB || code == 0x00BB ||
        code == 0x2039 || code == 0x203A) {
        return true;
    }
    return (code >= 0x2018 && code <= 0x201F) ||
        text::currency_symbols_block.contains(code) ||
        (code >= 0x300C && code <= 0x300F);
}

// A piece that is only trailing punctuation is written onto the current word.
// Its frames often run through the following pause, so they do not move the
// word's end or enter its confidence. A leading symbol is ordinary word text.
inline bool punctuation_only_piece(std::string_view piece) {
    while (!piece.empty()) {
        char32_t cp;
        const auto width = text::try_decode_first(piece, cp);
        if (!width || cp == '\'' || leading_symbol(cp)) return false;
        if (cp < 128 ? text::is_ascii_alnum(cp) :
            (text::is_unicode_letter(cp) || text::is_unicode_number(cp) || text::is_unicode_mark(cp))) return false;
        piece.remove_prefix(width);
    }
    return true;
}

inline std::vector<runtime::WordTimestamp> words_from_decoded_ctc_pieces(
    const std::vector<DecodedCtcPiece> & pieces,
    int64_t samples_per_frame,
    int64_t sample_offset,
    int64_t max_end_sample,
    int64_t model_sample_rate,
    int64_t input_sample_rate) {
    const auto sample = [&](int64_t frame) {
        return sample_offset + ctc_frame_to_input_sample(frame, samples_per_frame, model_sample_rate, input_sample_rate);
    };
    std::vector<runtime::WordTimestamp> words;
    decoders::append_word_timestamps(words, pieces.size(), [&](size_t i) {
        const auto & piece = pieces[i];
        const auto role = punctuation_only_piece(piece.text)
            ? decoders::PieceRole::UntimedPunctuation : decoders::PieceRole::Speech;
        return decoders::WordPiece{piece.text, role, piece.log_prob_sum, piece.frames};
    }, [&](size_t first, size_t last) {
        const auto start = sample(pieces[first].start_frame);
        auto end = sample(pieces[last].end_frame);
        if (max_end_sample > 0) end = std::min(end, max_end_sample);
        return runtime::TimeSpan{start, std::max(start + 1, end)};
    });
    return words;
}

}  // namespace engine::community_models::granite5asr
