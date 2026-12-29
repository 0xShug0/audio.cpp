#include "engine/framework/text/word_segmentation.h"
#include "engine/framework/text/codepoints.h"

#include <utf8proc.h>
#include <stdexcept>

namespace engine::text {
namespace {

bool is_han(char32_t cp) {
    return cjk_unified_ideographs_block.contains(cp) || cjk_extension_a_block.contains(cp) ||
           cjk_compatibility_ideographs_block.contains(cp) || cjk_extension_b_block.contains(cp) ||
           cjk_extension_c_block.contains(cp) || cjk_extension_d_block.contains(cp) ||
           cjk_extension_e_block.contains(cp);
}

template<class Char>
std::vector<std::basic_string<Char>> split(std::basic_string_view<Char> input, WordSplit mode,
                                           std::u32string_view separators) {
    std::vector<std::basic_string<Char>> words;
    const bool clean = mode == WordSplit::Alphanumeric || mode == WordSplit::AlphanumericJoinPunctuation;
    size_t begin = 0;
    bool join = false;
    const auto emit = [&](size_t end) {
        if (end == begin) return;
        const auto run = input.substr(begin, end - begin);
        if (join) words.back().append(run);
        else words.emplace_back(run);
        join = true;
    };
    for (size_t i = 0; i < input.size();) {
        char32_t cp = input[i];
        size_t width = 1;
        if constexpr (sizeof(Char) == 1) {
            if (cp >= 128) {
                width = try_decode_first(input.substr(i), cp);
                if (!width) throw std::invalid_argument("Invalid UTF-8 at byte offset " + std::to_string(i));
            }
        }
        const bool space = mode == WordSplit::JavascriptWhitespace ? is_javascript_whitespace(cp)
            : mode == WordSplit::AsciiWhitespace ? cp == ' ' || (cp >= 9 && cp <= 13)
            : is_extended_whitespace(cp);
        if (space || (!separators.empty() && separators.find(cp) != separators.npos)) {
            emit(i);
            join = false;
            begin = i + width;
        } else if (clean && is_han(cp)) {
            emit(i);
            words.emplace_back(input.substr(i, width));
            join = false;
            begin = i + width;
        } else if (clean && cp != '\'' && !is_unicode_letter(cp) && !is_unicode_number(cp)) {
            emit(i);
            if (mode == WordSplit::Alphanumeric) join = false;
            begin = i + width;
        }
        i += width;
    }
    emit(input.size());
    return words;
}

}  // namespace

std::vector<std::string> split_words(std::string_view input, WordSplit mode, std::u32string_view separators) {
    return split(input, mode, separators);
}

std::vector<std::u32string> split_words(std::u32string_view input, WordSplit mode, std::u32string_view separators) {
    return split(input, mode, separators);
}

bool is_unspaced_script(char32_t cp) noexcept {
    return is_han(cp) || kana.contains(cp) || thai_block.contains(cp) || (cp >= 0x20000 && cp <= 0x3134F);
}

bool is_trailing_punctuation(std::string_view piece) noexcept {
    if (piece.empty()) return false;
    while (!piece.empty()) {
        char32_t cp;
        const auto width = try_decode_first(piece, cp);
        if (!width) return false; // A byte fallback piece need not be valid UTF-8 on its own.
        const auto category = utf8proc_category(cp);
        if (category < UTF8PROC_CATEGORY_PC || category > UTF8PROC_CATEGORY_PO ||
            category == UTF8PROC_CATEGORY_PS || category == UTF8PROC_CATEGORY_PI || cp == '"') return false;
        piece.remove_prefix(width);
    }
    return true;
}

std::vector<SpeechWord> split_speech_words(std::string_view input) {
    const auto chars = utf8_to_utf32(input);
    std::vector<SpeechWord> words;
    std::u32string token;
    bool field = false;
    auto flush = [&](bool separator = false) {
        if (token.empty()) return;
        words.push_back({utf32_to_utf8(token), 0, {}, field || separator});
        field = separator;
        token.clear();
    };
    for (size_t i = 0; i < chars.size(); ++i) {
        auto c = chars[i];
        const auto prev = i ? chars[i - 1] : 0;
        const auto next = i + 1 < chars.size() ? chars[i + 1] : 0;
        const bool numeric = is_ascii_digit(prev) && is_ascii_digit(next);
        if (!c) continue;
        if (c == ' ' || std::u32string_view(U"\"“”„«»()[]{}<>*#•|~^_\\/@¡¿·").find(c) != std::u32string_view::npos ||
            (numeric && (c == ':' || c == '-'))) {
            flush(numeric && (c == ':' || c == '-'));
            continue;
        }
        if (c == '\'' && !(is_unicode_letter(prev) && is_unicode_letter(next))) continue;
        if (c == 0x200b || c == 0xfeff || c == 0xad || c == 0xfe0f ||
            utf8proc_get_property(c)->boundclass == UTF8PROC_BOUNDCLASS_EXTENDED_PICTOGRAPHIC) continue;
        if (c == '.' && next == '.') {
            while (i + 1 < chars.size() && chars[i + 1] == '.') ++i;
            c = ',';
        }
        if (c == ':' || c == ';' || c == U'…' || (c == '-' && (!next || next == ' '))) c = ',';
        if (c == '!' || c == '?' || ((c == '.' || c == ',') && !numeric)) {
            flush();
            if (!words.empty() && !words.back().mark) words.back().mark = static_cast<char>(c);
        } else {
            token += c;
        }
    }
    flush();
    return words;
}

}  // namespace engine::text
