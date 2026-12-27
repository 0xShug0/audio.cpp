#pragma once

#include "engine/framework/runtime/session.h"
#include "engine/framework/text/word_segmentation.h"
#include "engine/framework/text/codepoints.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include <string_view>
#include <vector>

namespace engine::decoders {

enum class WordBoundary { Spaces, SpacesAndUnspacedScripts };
enum class WordSpacing { Trim, Preserve };
enum class MarkerTiming { Separator, IncludeSentencePiece, IncludeInNextWord };
enum class PieceRole {
    Speech,
    UntimedPunctuation, // Attach to the preceding word without extending its span or score.
    TrailingPunctuation, // Explicit tokenizer metadata. Retain spacing and duration.
    AttachedPunctuation, // Consume a pending separator and extend the preceding token range.
};

struct WordPiece {
    std::string_view text;
    PieceRole role = PieceRole::Speech;
    double log_prob_sum = 0;
    int64_t frames = 0;
};

struct WordRange {
    std::string text;
    size_t first; // Inclusive source indices, excluding untimed punctuation.
    size_t last;
    double log_prob_sum = 0;
    int64_t frames = 0;
};

// A piece borrows its text only until the next read. Never split a piece or
// decode its bytes individually: adjacent byte tokens may form one character.
template<class Read, class Emit>
void group_word_pieces(size_t count, Read read, Emit emit,
                       WordBoundary boundary = WordBoundary::Spaces,
                       MarkerTiming marker = MarkerTiming::Separator,
                       WordSpacing spacing = WordSpacing::Trim) {
    constexpr std::string_view space = "\xe2\x96\x81";
    WordRange word{};
    size_t pending = count;
    std::string pending_space;
    bool separated = false;
    bool after_single = false;
    const auto flush = [&] {
        if (!word.text.empty()) {
            emit(std::move(word));
            word = {};
        }
    };
    for (size_t i = 0; i < count; ++i) {
        WordPiece piece = read(i);
        auto value = piece.text;
        if (value.empty()) continue;
        const bool marked = spacing == WordSpacing::Trim && value.substr(0, space.size()) == space;
        if (marked) {
            do { value.remove_prefix(space.size()); } while (value.substr(0, space.size()) == space);
        }
        const size_t prefix = !value.empty() && static_cast<unsigned char>(value.front()) > 32
            ? 0 : value.find_first_not_of(" \t\n\r\f\v");
        if (prefix == value.npos) {
            const bool timed = marker == MarkerTiming::IncludeInNextWord ||
                               (marked && marker == MarkerTiming::IncludeSentencePiece);
            pending = timed ? i : count;
            if (spacing == WordSpacing::Preserve) pending_space = piece.text;
            // Keep the previous word available for untimed punctuation across a separator.
            separated = true;
            after_single = false;
            continue;
        }
        value.remove_prefix(prefix);
        if (piece.role == PieceRole::UntimedPunctuation) {
            if (!word.text.empty()) word.text += value;
            // A decoded space closes the word even when attached to a mark.
            if (prefix) separated = true;
            continue;
        }
        if (piece.role == PieceRole::AttachedPunctuation) {
            separated = false;
            piece.role = PieceRole::TrailingPunctuation;
        }
        char32_t cp = 0;
        const bool single = boundary == WordBoundary::SpacesAndUnspacedScripts &&
                            text::try_decode_first(value, cp) && text::is_unspaced_script(cp);
        const bool trailing = piece.role == PieceRole::TrailingPunctuation ||
            (after_single && !single && !marked && !prefix && text::is_trailing_punctuation(value));
        if (separated || (!trailing && (marked || prefix || after_single || single))) flush();
        separated = false;
        if (word.text.empty()) {
            word.first = marked || prefix ? i : std::min(pending, i);
            if (spacing == WordSpacing::Preserve) {
                if (prefix) word.text.append(piece.text.data(), prefix);
                else word.text = std::move(pending_space);
                pending_space.clear();
            }
        } else if (trailing && (marked || prefix)) {
            word.text += ' ';
        }
        word.text += value;
        word.last = i;
        word.log_prob_sum += piece.log_prob_sum;
        word.frames += piece.frames;
        after_single = single || (trailing && after_single);
        pending = count;
    }
    flush();
}

// The caller maps a source token range to the input audio clock once per word.
template<class Read, class Span>
void append_word_timestamps(std::vector<runtime::WordTimestamp> & out, size_t count, Read read, Span span,
                            WordBoundary boundary = WordBoundary::Spaces,
                            MarkerTiming marker = MarkerTiming::Separator,
                            std::vector<size_t> * token_ends = nullptr) {
    group_word_pieces(count, read, [&](WordRange && word) {
        float confidence = 0;
        if (word.frames > 0 && std::isfinite(word.log_prob_sum))
            confidence = static_cast<float>(std::min(1.0, std::exp(word.log_prob_sum / word.frames)));
        out.push_back({span(word.first, word.last), std::move(word.text), confidence});
        if (token_ends) token_ends->push_back(word.last + 1);
    }, boundary, marker);
}

// Already decoded tokens use literal spaces. Preserve the original sample clock,
// including the first emission of a standalone whitespace token.
inline std::vector<runtime::WordTimestamp> group_word_timestamps(
    const std::vector<runtime::WordTimestamp> & tokens, WordSpacing spacing = WordSpacing::Trim) {
    std::vector<runtime::WordTimestamp> words;
    group_word_pieces(tokens.size(), [&](size_t i) { return WordPiece{tokens[i].word}; },
        [&](WordRange && word) {
            words.push_back({{tokens[word.first].span.start_sample, tokens[word.last].span.end_sample},
                             std::move(word.text)});
        }, WordBoundary::Spaces, MarkerTiming::IncludeInNextWord, spacing);
    return words;
}

}  // namespace engine::decoders
