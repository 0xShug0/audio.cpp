#include "engine/community_models/pokka_tts/chunking.h"

#include "engine/community_models/pokka_tts/frontend.h"
#include "engine/framework/text/codepoints.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace engine::community_models::pokka_tts {
namespace {

// Inline pronunciations `[word](/ipa/)` become one Supplementary Private Use
// code point each while the text is split, so neither the word splitter nor the
// shared chunker's character-level fallback can cut one.
class Pronunciations {
public:
    explicit Pronunciations(std::string_view text) {
        for (const char32_t c : text::utf8_to_utf32(text)) {
            if (c >= kFirst && c <= kLast) {  // already in use: split the text as it is
                held_ = std::string(text);
                return;
            }
        }
        for (const auto item : split_latin_items(text)) {
            // Only the `[word](/ipa/)` alternative yields a multi-byte item starting with '['.
            if (item.size() > 1 && item.front() == '[' && items_.size() <= kLast - kFirst) {
                held_ += text::utf32_to_utf8(std::u32string(1, static_cast<char32_t>(kFirst + items_.size())));
                items_.emplace_back(item);
            } else {
                held_.append(item);
            }
        }
    }

    const std::string & held() const { return held_; }

    std::string release(std::string_view held) const {
        if (items_.empty()) return std::string(held);
        std::string out;
        for (const auto & span : text::codepoint_spans(held)) {
            const auto index = static_cast<size_t>(span.codepoint) - kFirst;
            if (span.codepoint >= kFirst && index < items_.size()) out += items_[index];
            else out.append(span.text);
        }
        return out;
    }

private:
    static constexpr char32_t kFirst = 0xF0000;
    static constexpr char32_t kLast = 0xFFFFD;
    std::string held_;
    std::vector<std::string> items_;
};

bool is_closer(char32_t c) {
    return c == U'"' || c == U'\'' || c == U')' || c == U']' || c == U'”' || c == U'’' || c == U'»';
}

struct Word {
    size_t begin, end;  // bytes of the held chunk
    bool sentence_end, clause_end;
};

// Whitespace-separated words; the last character before closing quotes and
// brackets marks a sentence end or a clause break.
std::vector<Word> split_words(std::string_view held) {
    const auto spans = text::codepoint_spans(held);
    std::vector<Word> words;
    for (size_t i = 0; i < spans.size();) {
        if (text::is_unicode_whitespace(spans[i].codepoint)) {
            ++i;
            continue;
        }
        size_t j = i;
        while (j < spans.size() && !text::is_unicode_whitespace(spans[j].codepoint)) ++j;
        size_t k = j;
        while (k > i + 1 && is_closer(spans[k - 1].codepoint)) --k;
        const char32_t last = spans[k - 1].codepoint;
        words.push_back({spans[i].start, spans[j - 1].end, last == U'.' || last == U'!' || last == U'?' || last == U'…',
                         last == U',' || last == U';' || last == U':'});
        i = j;
    }
    return words;
}

class Splitter {
public:
    Splitter(const TokenChunkOptions & options, const ChunkEncoder & encode, const Pronunciations & pronunciations)
        : options_(options), encode_(encode), pronunciations_(pronunciations) {}

    void fit(std::string_view held) {
        auto source = release(held);
        auto tokens = encode_(source);
        if (tokens.size() <= options_.max_tokens) {
            emit(std::move(source), std::move(tokens));
            return;
        }
        const auto words = split_words(held);
        const auto run = [&](size_t first, size_t end) {
            return release(held.substr(words[first].begin, words[end - 1].end - words[first].begin));
        };
        for (size_t first = 0; first < words.size();) {
            // The longest run of whole words from `first` that fits.
            size_t fits = first;
            std::vector<int32_t> best;
            for (size_t end = first + 1; end <= words.size(); ++end) {
                auto ids = encode_(run(first, end));
                if (ids.size() > options_.max_tokens) break;
                fits = end;
                best = std::move(ids);
            }
            if (fits == first) {
                split_word(run(first, first + 1));
                ++first;
                continue;
            }
            size_t cut = fits;
            if (fits < words.size()) {
                cut = last_break(words, first, fits, &Word::sentence_end);
                if (cut == fits) cut = last_break(words, first, fits, &Word::clause_end);
                if (cut != fits) {
                    auto shorter = encode_(run(first, cut));
                    if (shorter.size() <= options_.max_tokens) best = std::move(shorter);
                    else cut = fits;
                }
            }
            emit(run(first, cut), std::move(best));
            first = cut;
        }
    }

    std::vector<EncodedChunk> take() { return std::move(out_); }

private:
    std::string release(std::string_view held) const { return pronunciations_.release(held); }

    // End of the run at the last word in (first, fits] that carries the break, else fits.
    static size_t last_break(const std::vector<Word> & words, size_t first, size_t fits, bool Word::*flag) {
        for (size_t end = fits; end > first; --end) {
            if (words[end - 1].*flag) return end;
        }
        return fits;
    }

    // One word over the budget: the longest code point prefixes that fit.
    void split_word(const std::string & word) {
        const auto measure = [&](const std::string & piece) { return static_cast<int64_t>(encode_(piece).size()); };
        for (auto & piece : text::process_codepoints(word, text::CodepointSplitOptions{
                 U"", static_cast<int64_t>(options_.max_tokens), measure})) {
            auto ids = encode_(piece);
            emit(std::move(piece), std::move(ids));
        }
    }

    void emit(std::string source, std::vector<int32_t> tokens) {
        if (tokens.size() > options_.max_tokens)
            throw std::runtime_error("pokka_tts: max_tokens cannot hold the tokens of one character");
        if (tokens.size() > options_.prefix_tokens) out_.push_back({std::move(source), std::move(tokens)});
    }

    const TokenChunkOptions & options_;
    const ChunkEncoder & encode_;
    const Pronunciations & pronunciations_;
    std::vector<EncodedChunk> out_;
};

}  // namespace

std::vector<EncodedChunk> encode_text_chunks(std::string_view text, const TokenChunkOptions & options,
                                             const ChunkEncoder & encode) {
    if (options.max_tokens <= options.prefix_tokens)
        throw std::invalid_argument("pokka_tts: max_tokens must exceed the prefix tokens");
    if (!encode) throw std::invalid_argument("pokka_tts: chunk encoder is empty");
    const Pronunciations pronunciations(text);
    Splitter splitter(options, encode, pronunciations);
    for (const auto & chunk : text::split_text_chunks(pronunciations.held(), options.chunk_size, options.mode))
        splitter.fit(chunk);
    return splitter.take();
}

}  // namespace engine::community_models::pokka_tts
