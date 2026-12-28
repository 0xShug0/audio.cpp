#include "engine/framework/text/pronunciation/phoneme_alignment.h"
#include "engine/framework/text/word_segmentation.h"
#include "engine/framework/text/codepoints.h"
#include "word_timestamps.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <utility>

namespace engine::models::sanotts::word_timestamps {
namespace {

// Marks that end a spoken word. Apostrophes and hyphens are not in this list:
// they stay inside a word ("don't", "well-known").
constexpr std::u32string_view kWordEndMarks = U"!\"(),.:;?—“”";

bool is_word_end_mark(const std::string & symbol) {
    char32_t cp;
    return !symbol.empty() && text::try_decode_first(symbol, cp) == symbol.size() &&
           kWordEndMarks.find(cp) != kWordEndMarks.npos;
}

struct StreamChar {
    size_t group;
    size_t index;   // position within the group's code points
    size_t count;   // code points in the group
};

// Frame range of one code point of a group, spread evenly over the group.
FrameRange char_frames(const PhonemeGroup & group, size_t index, size_t count) {
    const int64_t length = group.frames.end - group.frames.start;
    const auto n = static_cast<int64_t>(count);
    const auto i = static_cast<int64_t>(index);
    return {group.frames.start + length * i / n, group.frames.start + length * (i + 1) / n};
}

// Global alignment of the words' phonemes against the stream's phonemes.
// Each stream code point that matches (or substitutes for) a word code point
// belongs to that word, so a group shared by two words is split in time, and
// a word split across groups spans them. Returns, per word, the first and
// last stream index it covers (-1 when none), or empty if the match is poor.
std::vector<std::pair<int64_t, int64_t>> align_words_to_stream(
    const std::vector<PhonemeGroup> & groups,
    const std::vector<std::string> & word_phonemes,
    std::vector<StreamChar> & stream_out) {
    std::vector<std::vector<std::string>> words;
    for (const auto & word : word_phonemes) words.push_back(text::split_codepoints(word));
    std::vector<std::string> stream;
    for (size_t g = 0; g < groups.size(); ++g) {
        auto chars = text::split_codepoints(groups[g].phonemes);
        for (size_t c = 0; c < chars.size(); ++c) {
            stream.push_back(std::move(chars[c]));
            stream_out.push_back({g, c, chars.size()});
        }
    }
    auto alignment = text::align_word_phonemes(stream, words);
    if (!alignment.reference_size || alignment.edits * 2 > alignment.reference_size) return {};
    return std::move(alignment.ranges);
}

}  // namespace

bool is_phoneme_symbol(const std::string & symbol) {
    return !symbol.empty() && symbol != " " && !is_word_end_mark(symbol) &&
        symbol != "'" && symbol != "-";
}

std::vector<std::string> text_words(const std::string & text) {
    return text::split_words(text, text::WordSplit::AsciiWhitespace, kWordEndMarks);
}

std::vector<PhonemeGroup> phoneme_word_ranges(
    const std::vector<int32_t> & token_ids,
    const std::vector<int64_t> & token_frames,
    const SymbolLookup & symbol_for) {
    std::vector<PhonemeGroup> groups;
    PhonemeGroup current;
    bool open = false;
    int64_t frame = 0;
    const size_t count = std::min(token_ids.size(), token_frames.size());
    for (size_t index = 0; index < count; ++index) {
        const int64_t start = frame;
        frame += token_frames[index];
        const std::string symbol = symbol_for(token_ids[index]);
        if (!is_phoneme_symbol(symbol)) {
            // Spaces, word-end marks and specials end the group. Apostrophes
            // and hyphens are skipped and stay inside it.
            const bool breaks = symbol.empty() || symbol == " " || is_word_end_mark(symbol);
            if (breaks && open) {
                groups.push_back(current);
                current = PhonemeGroup{};
                open = false;
            }
            continue;
        }
        if (!open) {
            current.frames.start = start;
            open = true;
        }
        current.frames.end = frame;
        current.phonemes += symbol;
    }
    if (open) {
        groups.push_back(current);
    }
    return groups;
}

std::vector<LabeledRange> label_ranges(
    const std::vector<PhonemeGroup> & groups,
    const std::vector<std::string> & words,
    const WordPhonemizer & phonemize_word) {
    std::vector<LabeledRange> out;
    if (groups.empty()) {
        return out;
    }
    if (groups.size() == words.size()) {
        out.reserve(groups.size());
        for (size_t i = 0; i < groups.size(); ++i) {
            out.push_back({groups[i].frames, words[i]});
        }
        return out;
    }
    std::vector<std::string> word_phonemes;
    word_phonemes.reserve(words.size());
    for (const auto & word : words) {
        word_phonemes.push_back(phonemize_word ? phonemize_word(word) : std::string{});
    }
    std::vector<StreamChar> stream;
    const auto extent = align_words_to_stream(groups, word_phonemes, stream);
    if (!extent.empty()) {
        for (size_t w = 0; w < words.size(); ++w) {
            if (extent[w].first < 0) {
                continue;   // no audible phonemes matched this word
            }
            const auto & first = stream[static_cast<size_t>(extent[w].first)];
            const auto & last = stream[static_cast<size_t>(extent[w].second)];
            const FrameRange start_frames =
                char_frames(groups[first.group], first.index, first.count);
            const FrameRange end_frames =
                char_frames(groups[last.group], last.index, last.count);
            out.push_back({{start_frames.start, end_frames.end}, words[w]});
        }
        return out;
    }
    std::string joined;
    for (const auto & word : words) {
        if (!joined.empty()) {
            joined += ' ';
        }
        joined += word;
    }
    out.push_back({{groups.front().frames.start, groups.back().frames.end}, joined});
    return out;
}

}  // namespace engine::models::sanotts::word_timestamps
