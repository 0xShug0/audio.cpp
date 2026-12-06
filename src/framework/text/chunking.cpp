#include "engine/framework/text/chunking.h"

#include "engine/framework/io/text.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/text/markup_tags.h"
#include "engine/framework/text/utf8.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace engine::text {
namespace {

struct Utf8Span {
    size_t start = 0;
    size_t end = 0;
    std::string_view text;
};

struct WordRange {
    size_t span_start = 0;
    size_t span_end = 0;
    size_t byte_start = 0;
    size_t byte_end = 0;
    bool sentence_break = false;
    bool clause_break = false;
    bool tag = false;  // a tag-aware tag unit: never cut, never merged
    // A paired tag (<whisper>...</whisper>): the bytes of the words between its tags.
    size_t inner_start = 0;
    size_t inner_end = 0;
};

struct TextUnit {
    size_t span_start = 0;
    size_t span_end = 0;
    size_t byte_start = 0;
    size_t byte_end = 0;
    bool tag = false;
    bool sentence_break = false;
    // A paired tag (<whisper>...</whisper>) is one unit; these are the bytes of the words between its tags.
    size_t inner_start = 0;
    size_t inner_end = 0;
};

bool is_ascii_space(std::string_view token) noexcept {
    return token.size() == 1 && std::isspace(static_cast<unsigned char>(token.front())) != 0;
}

bool is_ascii_line_break(std::string_view token) noexcept {
    return token == "\n" || token == "\r";
}

bool is_horizontal_ascii_space(std::string_view token) noexcept {
    return token == " " || token == "\t" || token == "\f" || token == "\v";
}

bool is_sentence_break(std::string_view token) {
    return token == "." || token == "!" || token == "?" ||
           token == u8"。" || token == u8"！" || token == u8"？";
}

// Closing quotes and brackets that end a sentence together with the stop before
// them: `money."`, `ready?)`, `»`, `」`. Tag-aware units end at the stop, so
// without this the closer opened the next sentence and chunk.
bool is_sentence_closer(std::string_view token) {
    return token == "\"" || token == "'" || token == ")" ||
           token == u8"”" || token == u8"’" || token == u8"»" ||
           token == u8"」" || token == u8"』" || token == u8"）";
}

// True when spans [start, end) end in a sentence stop, optionally followed by
// closing quotes or brackets.
bool ends_sentence(const std::vector<Utf8Span> & spans, size_t start, size_t end) {
    while (end > start && is_sentence_closer(spans[end - 1].text)) {
        --end;
    }
    return end > start && is_sentence_break(spans[end - 1].text);
}

bool is_clause_break(std::string_view token) {
    return token == "," || token == ";" || token == ":" ||
           token == u8"，" || token == u8"、" || token == u8"；" || token == u8"：";
}

bool is_cjk_punctuation_delimiter(std::string_view token) noexcept {
    // Full-width CJK sentence/clause punctuation (。！？，、；：) separates words
    // even without ASCII spaces — CJK text has no inter-word spaces, so without
    // this a whole paragraph parses as one word and Default-mode chunking can
    // never split it at the codepoint budget (only TagAware/Japanese could).
    // ASCII punctuation stays attached to its word so space-delimited Latin
    // text is unaffected.
    const auto leading = static_cast<unsigned char>(token.front());
    return leading >= 0x80 && (is_sentence_break(token) || is_clause_break(token));
}

bool is_cjk_letter(std::string_view token) noexcept {
    if (token.size() != 3) {
        return false;
    }
    const uint32_t cp = ((static_cast<unsigned char>(token[0]) & 0x0FU) << 12) |
        ((static_cast<unsigned char>(token[1]) & 0x3FU) << 6) | (static_cast<unsigned char>(token[2]) & 0x3FU);
    return (cp >= 0x3040U && cp <= 0x30FFU) || (cp >= 0x3400U && cp <= 0x4DBFU) ||
        (cp >= 0x4E00U && cp <= 0x9FFFU) || (cp >= 0xAC00U && cp <= 0xD7A3U);
}

bool is_tag_open(std::string_view token) {
    return token == "[" || token == "<" || token == "(";
}

// End of the closing quotes and brackets that belong to the sentence stop just
// before `pos`. `"`, `'` and `’` also open words (`'Tis`, `’90s`, a quote right
// after a stop), so they belong to the stop only when the run of closers ends at
// whitespace, the end of the text or a tag, or when an unambiguous closer
// follows them.
size_t sentence_closers_end(const std::vector<Utf8Span> & spans, size_t pos) {
    size_t end = pos;
    size_t run_end = pos;
    while (run_end < spans.size() && is_sentence_closer(spans[run_end].text)) {
        const auto token = spans[run_end].text;
        ++run_end;
        if (token != "\"" && token != "'" && token != u8"’") {
            end = run_end;
        }
    }
    if (run_end == spans.size() || is_ascii_space(spans[run_end].text) || is_tag_open(spans[run_end].text)) {
        end = run_end;
    }
    return end;
}

bool is_tag_close(std::string_view token, std::string_view open) {
    return (open == "[" && token == "]") || (open == "<" && token == ">") ||
           (open == "(" && token == ")");
}

std::vector<Utf8Span> split_utf8_spans(std::string_view text, std::string_view label) {
    std::vector<Utf8Span> spans;
    spans.reserve(utf8_codepoint_count(text, label));
    for (size_t pos = 0; pos < text.size();) {
        const auto ch = static_cast<unsigned char>(text[pos]);
        size_t width = 0;
        if (ch <= 0x7FU) {
            width = 1;
        } else if ((ch & 0xE0U) == 0xC0U) {
            width = 2;
        } else if ((ch & 0xF0U) == 0xE0U) {
            width = 3;
        } else if ((ch & 0xF8U) == 0xF0U) {
            width = 4;
        } else {
            throw std::runtime_error(std::string(label) + " contains invalid UTF-8");
        }
        if (pos + width > text.size()) {
            throw std::runtime_error(std::string(label) + " contains truncated UTF-8");
        }
        for (size_t i = 1; i < width; ++i) {
            if (!is_utf8_continuation(static_cast<unsigned char>(text[pos + i]))) {
                throw std::runtime_error(std::string(label) + " contains invalid UTF-8 continuation byte");
            }
        }
        spans.push_back({pos, pos + width, text.substr(pos, width)});
        pos += width;
    }
    return spans;
}

// Words of spans [begin, end), the whole text by default.
std::vector<WordRange> split_word_ranges(
    const std::vector<Utf8Span> & spans,
    size_t begin = 0,
    size_t end = std::numeric_limits<size_t>::max()) {
    end = std::min(end, spans.size());
    std::vector<WordRange> words;
    size_t span_pos = begin;
    while (span_pos < end) {
        while (span_pos < end && is_ascii_space(spans[span_pos].text)) {
            ++span_pos;
        }
        if (span_pos >= end) {
            break;
        }
        // A CJK punctuation token forms a word of its own (attached to nothing),
        // so a subsequent run never absorbs it and boundaries can land on it.
        if (is_cjk_punctuation_delimiter(spans[span_pos].text)) {
            words.push_back({
                span_pos,
                span_pos + 1,
                spans[span_pos].start,
                spans[span_pos].end,
                is_sentence_break(spans[span_pos].text),
                is_clause_break(spans[span_pos].text),
            });
            span_pos += 1;
            continue;
        }
        const size_t word_start = span_pos;
        size_t word_end = span_pos + 1;
        while (word_end < end &&
               !is_ascii_space(spans[word_end].text) &&
               !is_cjk_punctuation_delimiter(spans[word_end].text)) {
            ++word_end;
        }
        const auto last = spans[word_end - 1].text;
        words.push_back({
            word_start,
            word_end,
            spans[word_start].start,
            spans[word_end - 1].end,
            is_sentence_break(last),
            is_clause_break(last),
        });
        span_pos = word_end;
    }
    return words;
}

// A run of hanzi, kana or Hangul without punctuation has no word boundary, so it used to come back as one chunk over
// the budget, which a model with a per-chunk length limit cuts short. Cut such words into about equal pieces, as
// Japanese mode does, but only between two CJK letters, so tags, numbers and Latin text inside the word stay whole. A
// word without such a boundary, like a long Latin word, stays whole.
std::vector<WordRange> fit_cjk_runs(
    const std::vector<Utf8Span> & spans,
    const std::vector<WordRange> & words,
    int64_t codepoint_budget) {
    const auto budget = static_cast<size_t>(codepoint_budget);
    std::vector<WordRange> out;
    out.reserve(words.size());
    for (const auto & word : words) {
        const size_t length = word.span_end - word.span_start;
        std::vector<size_t> cuts;
        if (length > budget && !word.tag) {
            for (size_t pos = word.span_start + 1; pos < word.span_end; ++pos) {
                if (is_cjk_letter(spans[pos - 1].text) && is_cjk_letter(spans[pos].text)) {
                    cuts.push_back(pos);
                }
            }
        }
        if (cuts.empty()) {
            out.push_back(word);
            continue;
        }
        const size_t pieces = (length + budget - 1) / budget;
        size_t start = word.span_start;
        for (size_t i = 1; i < pieces; ++i) {
            // The allowed cut nearest to the equal-piece position, after the previous cut.
            const size_t ideal = word.span_start + length * i / pieces;
            const auto next = std::lower_bound(cuts.begin(), cuts.end(), ideal);
            size_t cut = next != cuts.end() && *next > start ? *next : 0;
            if (next != cuts.begin() && *std::prev(next) > start && (cut == 0 || ideal - *std::prev(next) < cut - ideal)) {
                cut = *std::prev(next);
            }
            if (cut == 0) {
                continue;
            }
            out.push_back({start, cut, spans[start].start, spans[cut - 1].end, false, false});
            start = cut;
        }
        out.push_back({start, word.span_end, spans[start].start, spans[word.span_end - 1].end,
            word.sentence_break, word.clause_break});
    }
    return out;
}

std::vector<TextUnit> split_tag_aware_units(const std::vector<Utf8Span> & spans) {
    std::vector<TextUnit> units;
    size_t span_pos = 0;
    while (span_pos < spans.size()) {
        while (span_pos < spans.size() && is_ascii_space(spans[span_pos].text)) {
            ++span_pos;
        }
        if (span_pos >= spans.size()) {
            break;
        }

        const size_t unit_start = span_pos;
        bool tag = false;
        size_t inner_start = 0;
        size_t inner_end = 0;
        if (is_tag_open(spans[span_pos].text)) {
            const auto open = spans[span_pos].text;
            ++span_pos;
            while (span_pos < spans.size() && !is_tag_close(spans[span_pos].text, open)) {
                ++span_pos;
            }
            if (span_pos < spans.size()) {
                ++span_pos;
                tag = true;
                // An opening tag with its closing tag later in the text: the tags and the words between them
                // are one unit, so a chunk boundary never falls inside. Special tokens (<|speaker:0|>), closing and
                // self-closing tags have no pair.
                const auto tag_text = [&spans](size_t start, size_t end) {
                    return std::string_view(spans[start].text.data(), spans[end - 1].end - spans[start].start);
                };
                const auto opening = tag_text(unit_start, span_pos);
                const auto name = open == "<" && !is_closing_markup_tag(opening) && !is_self_closing_markup_tag(opening)
                    ? markup_tag_name(opening)
                    : std::string();
                for (size_t close = span_pos; !name.empty() && close < spans.size(); ++close) {
                    if (!is_tag_open(spans[close].text)) {
                        continue;
                    }
                    size_t close_end = close + 1;
                    while (close_end < spans.size() && !is_tag_close(spans[close_end].text, spans[close].text)) {
                        ++close_end;
                    }
                    if (close_end == spans.size()) {
                        break;
                    }
                    ++close_end;
                    const auto closing = tag_text(close, close_end);
                    if (is_closing_markup_tag(closing) && markup_tag_name(closing) == name) {
                        inner_start = spans[span_pos - 1].end;
                        inner_end = spans[close].start;
                        span_pos = close_end;
                        break;
                    }
                    close = close_end - 1;
                }
            } else {
                span_pos = unit_start + 1;
                while (span_pos < spans.size() &&
                       !is_ascii_space(spans[span_pos].text) &&
                       !is_tag_open(spans[span_pos].text)) {
                    ++span_pos;
                }
            }
        } else {
            ++span_pos;
            while (span_pos < spans.size() &&
                   !is_ascii_space(spans[span_pos].text) &&
                   !is_tag_open(spans[span_pos].text) &&
                   !is_sentence_break(spans[span_pos - 1].text)) {
                ++span_pos;
            }
            if (is_sentence_break(spans[span_pos - 1].text)) {
                span_pos = sentence_closers_end(spans, span_pos);
            }
        }

        units.push_back({
            unit_start,
            span_pos,
            spans[unit_start].start,
            spans[span_pos - 1].end,
            tag,
            !tag && ends_sentence(spans, unit_start, span_pos),
            inner_start,
            inner_end,
        });
    }
    return units;
}

// Packs words into chunks of at most codepoint_budget codepoints (a single word over the budget is a chunk of its
// own), ending each chunk at the last sentence break that fits, else the last clause break, else the last word.
std::vector<std::string> pack_word_ranges(
    const std::string & text,
    const std::vector<WordRange> & words,
    int64_t codepoint_budget) {
    std::vector<std::string> chunks;
    size_t word_start = 0;
    while (word_start < words.size()) {
        size_t hard_end = word_start;
        while (hard_end < words.size()) {
            const size_t chunk_span_start = words[word_start].span_start;
            const size_t candidate_span_end = words[hard_end].span_end;
            const auto chunk_codepoints = static_cast<int64_t>(candidate_span_end - chunk_span_start);
            if (chunk_codepoints > codepoint_budget) {
                break;
            }
            ++hard_end;
        }

        if (hard_end == word_start) {
            hard_end = word_start + 1;
        }

        size_t chunk_end = hard_end;
        if (hard_end < words.size() && hard_end > word_start + 1) {
            bool at_sentence = false;
            for (size_t i = hard_end; i > word_start + 1; --i) {
                if (words[i - 1].sentence_break) {
                    chunk_end = i;
                    at_sentence = true;
                    break;
                }
            }
            // A sentence that ends right at the budget is a whole chunk, not cut back to its last clause break.
            if (!at_sentence) {
                for (size_t i = hard_end; i > word_start + 1; --i) {
                    if (words[i - 1].clause_break) {
                        chunk_end = i;
                        break;
                    }
                }
            }
        }

        const size_t byte_start = words[word_start].byte_start;
        const size_t byte_end = words[chunk_end - 1].byte_end;
        auto chunk = engine::io::trim_ascii_whitespace(text.substr(byte_start, byte_end - byte_start));
        if (!chunk.empty()) {
            chunks.push_back(std::move(chunk));
        }
        word_start = chunk_end;
    }
    return chunks;
}

// Tag-aware words: the word_budget words of each text unit, with a tag unit as one word that is never cut. A unit's
// closing quotes and brackets after its sentence stop stay with the stop, and the unit's last word carries its
// sentence break.
std::vector<WordRange> split_tag_aware_word_ranges(const std::vector<Utf8Span> & spans) {
    std::vector<WordRange> words;
    for (const auto & unit : split_tag_aware_units(spans)) {
        if (unit.tag) {
            words.push_back({unit.span_start, unit.span_end, unit.byte_start, unit.byte_end, false, false, true,
                unit.inner_start, unit.inner_end});
            continue;
        }
        auto unit_words = split_word_ranges(spans, unit.span_start, unit.span_end);
        while (unit_words.size() > 1 &&
               unit_words.back().span_end - unit_words.back().span_start == 1 &&
               is_sentence_closer(spans[unit_words.back().span_start].text)) {
            const auto closer = unit_words.back();
            unit_words.pop_back();
            unit_words.back().span_end = closer.span_end;
            unit_words.back().byte_end = closer.byte_end;
        }
        if (!unit_words.empty()) {
            unit_words.back().sentence_break = unit_words.back().sentence_break || unit.sentence_break;
        }
        words.insert(words.end(), unit_words.begin(), unit_words.end());
    }
    return words;
}

std::vector<std::string> split_text_chunks_default(
    std::string_view text,
    int64_t codepoint_budget) {
    if (codepoint_budget <= 0) {
        throw std::runtime_error("text chunk budget must be positive");
    }
    const std::string trimmed = engine::io::trim_ascii_whitespace(std::string(text));
    if (trimmed.empty()) {
        return {};
    }
    const auto spans = split_utf8_spans(trimmed, "text chunk");
    if (static_cast<int64_t>(spans.size()) <= codepoint_budget) {
        return {trimmed};
    }

    const auto words = fit_cjk_runs(spans, split_word_ranges(spans), codepoint_budget);
    if (words.empty()) {
        return {};
    }

    return pack_word_ranges(trimmed, words, codepoint_budget);
}

std::vector<std::string> split_text_chunks_tag_aware(
    std::string_view text,
    int64_t codepoint_budget) {
    if (codepoint_budget <= 0) {
        throw std::runtime_error("text chunk budget must be positive");
    }
    const std::string trimmed = engine::io::trim_ascii_whitespace(std::string(text));
    if (trimmed.empty()) {
        return {};
    }
    const auto spans = split_utf8_spans(trimmed, "tag-aware text chunk");
    if (static_cast<int64_t>(spans.size()) <= codepoint_budget) {
        return {trimmed};
    }
    // word_budget's splitting (words, CJK punctuation, CJK runs cut to the budget), with each tag kept whole.
    const auto words = fit_cjk_runs(spans, split_tag_aware_word_ranges(spans), codepoint_budget);
    // A paired tag longer than the budget is chunked on its own: its words by these same rules, within the budget
    // left after the tags, and each piece wrapped in the tags again. The words around it are packed as usual.
    std::vector<std::string> chunks;
    size_t start = 0;
    for (size_t i = 0; i <= words.size(); ++i) {
        const bool long_pair = i < words.size() && words[i].inner_end > words[i].inner_start &&
            static_cast<int64_t>(words[i].span_end - words[i].span_start) > codepoint_budget;
        if (i < words.size() && !long_pair) {
            continue;
        }
        for (auto & chunk : pack_word_ranges(
                 trimmed, std::vector<WordRange>(words.begin() + start, words.begin() + i), codepoint_budget)) {
            chunks.push_back(std::move(chunk));
        }
        if (long_pair) {
            const auto & pair = words[i];
            const auto open = trimmed.substr(pair.byte_start, pair.inner_start - pair.byte_start);
            const auto close = trimmed.substr(pair.inner_end, pair.byte_end - pair.inner_end);
            const auto tags = static_cast<int64_t>(utf8_codepoint_count(open + close, "tag-aware paired tag"));
            const auto inner = trimmed.substr(pair.inner_start, pair.inner_end - pair.inner_start);
            for (const auto & piece : split_text_chunks_tag_aware(inner, std::max<int64_t>(1, codepoint_budget - tags))) {
                chunks.push_back(open + piece + close);
            }
        }
        start = i + 1;
    }
    return chunks;
}

std::vector<std::string> split_text_chunks_japanese(
    std::string_view text,
    int64_t codepoint_budget) {
    if (codepoint_budget <= 0) {
        throw std::runtime_error("text chunk budget must be positive");
    }
    const std::string trimmed = engine::io::trim_ascii_whitespace(std::string(text));
    if (trimmed.empty()) {
        return {};
    }
    const auto spans = split_utf8_spans(trimmed, "Japanese text chunk");
    if (static_cast<int64_t>(spans.size()) <= codepoint_budget) {
        return {trimmed};
    }

    std::vector<std::string> chunks;
    size_t start = 0;
    while (start < spans.size()) {
        while (start < spans.size() && is_ascii_space(spans[start].text)) {
            ++start;
        }
        if (start >= spans.size()) {
            break;
        }

        const size_t hard_end = std::min(
            spans.size(),
            start + static_cast<size_t>(codepoint_budget));
        size_t end = hard_end;
        if (hard_end < spans.size()) {
            for (size_t i = hard_end; i > start + 1; --i) {
                if (is_sentence_break(spans[i - 1].text)) {
                    end = i;
                    break;
                }
            }
            if (end == hard_end) {
                for (size_t i = hard_end; i > start + 1; --i) {
                    if (is_clause_break(spans[i - 1].text)) {
                        end = i;
                        break;
                    }
                }
            }
        }

        auto chunk = engine::io::trim_ascii_whitespace(
            trimmed.substr(spans[start].start, spans[end - 1].end - spans[start].start));
        if (!chunk.empty()) {
            chunks.push_back(std::move(chunk));
        }
        start = end;
    }
    return chunks;
}

void append_endline_chunk(
    const std::string & chunk,
    int64_t codepoint_budget,
    std::vector<std::string> & chunks) {
    if (chunk.empty()) {
        return;
    }
    if (static_cast<int64_t>(utf8_codepoint_count(chunk, "endline text chunk")) <= codepoint_budget) {
        chunks.push_back(chunk);
        return;
    }
    auto pieces = split_text_chunks_japanese(chunk, codepoint_budget);
    chunks.insert(
        chunks.end(),
        std::make_move_iterator(pieces.begin()),
        std::make_move_iterator(pieces.end()));
}

std::vector<std::string> split_text_chunks_endline(
    std::string_view text,
    int64_t codepoint_budget) {
    if (codepoint_budget <= 0) {
        throw std::runtime_error("text chunk budget must be positive");
    }
    const std::string trimmed = engine::io::trim_ascii_whitespace(std::string(text));
    if (trimmed.empty()) {
        return {};
    }
    const auto spans = split_utf8_spans(trimmed, "endline text chunk");

    std::vector<std::string> chunks;
    size_t chunk_start = 0;
    for (size_t i = 0; i < spans.size(); ++i) {
        if (!is_sentence_break(spans[i].text)) {
            continue;
        }

        size_t next = i + 1;
        while (next < spans.size() && is_horizontal_ascii_space(spans[next].text)) {
            ++next;
        }
        const bool followed_by_line_end =
            next >= spans.size() || is_ascii_line_break(spans[next].text);
        if (!followed_by_line_end) {
            continue;
        }

        auto chunk = engine::io::trim_ascii_whitespace(
            trimmed.substr(spans[chunk_start].start, spans[i].end - spans[chunk_start].start));
        append_endline_chunk(chunk, codepoint_budget, chunks);
        chunk_start = i + 1;
    }

    if (chunk_start < spans.size()) {
        auto tail = engine::io::trim_ascii_whitespace(
            trimmed.substr(spans[chunk_start].start, spans.back().end - spans[chunk_start].start));
        append_endline_chunk(tail, codepoint_budget, chunks);
    }
    return chunks;
}

}  // namespace

std::string_view text_chunk_mode_name(TextChunkMode mode) {
    switch (mode) {
    case TextChunkMode::Default:
        return "default";
    case TextChunkMode::TagAware:
        return "tag_aware";
    case TextChunkMode::Japanese:
        return "japanese";
    case TextChunkMode::Endline:
        return "endline";
    }
    return "unknown";
}

std::vector<std::string> split_text_chunks(
    std::string_view text,
    int64_t codepoint_budget) {
    return split_text_chunks_default(text, codepoint_budget);
}

std::vector<std::string> split_text_chunks(
    std::string_view text,
    int64_t codepoint_budget,
    TextChunkMode mode) {
    if (mode == TextChunkMode::TagAware) {
        return split_text_chunks_tag_aware(text, codepoint_budget);
    }
    if (mode == TextChunkMode::Japanese) {
        return split_text_chunks_japanese(text, codepoint_budget);
    }
    if (mode == TextChunkMode::Endline) {
        return split_text_chunks_endline(text, codepoint_budget);
    }
    return split_text_chunks_default(text, codepoint_budget);
}

std::optional<int64_t> parse_text_chunk_size_override(
    const std::unordered_map<std::string, std::string> & options) {
    const auto match = runtime::find_option_match(options, {"text_chunk_size", "chunk_size"});
    if (!match.has_value()) {
        return std::nullopt;
    }
    size_t consumed = 0;
    const int64_t value = std::stoll(match->value, &consumed);
    if (consumed != match->value.size()) {
        throw std::runtime_error(std::string(match->key) + " must be an integer");
    }
    if (value <= 0) {
        throw std::runtime_error(std::string(match->key) + " must be positive");
    }
    return value;
}

std::optional<TextChunkMode> parse_text_chunk_mode_override(
    const std::unordered_map<std::string, std::string> & options) {
    const auto match = runtime::find_option_match(options, {"text_chunk_mode", "chunk_mode"});
    if (!match.has_value()) {
        return std::nullopt;
    }
    const std::string & value = match->value;
    if (value == "default" || value == "word_budget") {
        return TextChunkMode::Default;
    }
    if (value == "tag_aware" || value == "tag-aware" || value == "tagaware") {
        return TextChunkMode::TagAware;
    }
    if (value == "japanese" || value == "ja") {
        return TextChunkMode::Japanese;
    }
    if (value == "endline") {
        return TextChunkMode::Endline;
    }
    throw std::runtime_error(
        std::string(match->key) +
        " must be one of default (or alias: word_budget), tag_aware, japanese, endline");
}

}  // namespace engine::text
