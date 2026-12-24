#include "text.h"

#include "engine/framework/io/text.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/preparation.h"

#include <utf8proc.h>

#include <algorithm>
#include <optional>
#include <string_view>

namespace engine::community_models::tinyasr {
namespace {

constexpr std::string_view kWordMarker = "\xE2\x96\x81";

void erase_all(std::string & text, std::string_view piece) {
    for (size_t at = text.find(piece); at != std::string::npos; at = text.find(piece, at)) {
        text.erase(at, piece.size());
    }
}

size_t count(std::string_view text, std::string_view piece) {
    size_t result = 0;
    for (size_t at = text.find(piece); at != std::string_view::npos; at = text.find(piece, at + piece.size())) {
        ++result;
    }
    return result;
}

bool is_alphanumeric(char32_t cp) {
    const auto category = utf8proc_category(static_cast<utf8proc_int32_t>(cp));
    return (category >= UTF8PROC_CATEGORY_LU && category <= UTF8PROC_CATEGORY_LO) ||
           (category >= UTF8PROC_CATEGORY_ND && category <= UTF8PROC_CATEGORY_NO);
}

}  // namespace

std::string token_text(const std::string & token) {
    constexpr std::string_view kDuplicate = "<dup:";
    if (token.size() < 2 || token.front() != '<' || token.back() != '>') {
        return token;
    }
    if (token.rfind(kDuplicate, 0) == 0) {
        const size_t separator = token.find(':', kDuplicate.size());
        if (separator != std::string::npos) {
            // The piece can be a special token itself: "<dup:ru:<unk>>".
            return token_text(token.substr(separator + 1, token.size() - separator - 2));
        }
    }
    return {};
}

std::string decode_tokens(const std::vector<std::string> & vocabulary, const std::vector<int32_t> & tokens) {
    std::string text;
    for (const int32_t token : tokens) {
        text += token_text(vocabulary.at(static_cast<size_t>(token)));
    }
    for (size_t at = text.find(kWordMarker); at != std::string::npos; at = text.find(kWordMarker, at)) {
        text.replace(at, kWordMarker.size(), " ");
    }
    return io::trim_ascii_whitespace(std::move(text));
}

std::vector<TokenWord> split_words(const std::vector<std::string> & vocabulary, const std::vector<int32_t> & tokens) {
    std::vector<TokenWord> words;
    const auto close = [&](size_t first, size_t end) {
        auto text = decode_tokens(vocabulary, {tokens.begin() + static_cast<std::ptrdiff_t>(first),
                                               tokens.begin() + static_cast<std::ptrdiff_t>(end)});
        if (!text.empty()) {
            words.push_back({std::move(text), first, end - 1});
        }
    };
    size_t first = 0;
    for (size_t i = 1; i < tokens.size(); ++i) {
        if (token_text(vocabulary.at(static_cast<size_t>(tokens[i]))).rfind(kWordMarker, 0) == 0) {
            close(first, i);
            first = i;
        }
    }
    if (!tokens.empty()) {
        close(first, tokens.size());
    }
    return words;
}

std::string finish_segment(std::string text, bool add_full_stop) {
    static const std::vector<std::string> kTrailing{" ", ",", ":", ";", "\xE2\x80\x94", "-"};
    static const text::normalization::TerminalPunctuation kTerminal{".", {".", "?", "!", "\xE2\x80\xA6"}};
    erase_all(text, "\"");
    if (count(text, "\xC2\xAB") != count(text, "\xC2\xBB")) {
        erase_all(text, "\xC2\xAB");
        erase_all(text, "\xC2\xBB");
    }
    text = io::trim_ascii_whitespace(std::move(text));
    for (bool trimmed = true; trimmed;) {
        trimmed = false;
        for (const auto & piece : kTrailing) {
            if (text.size() >= piece.size() && text.compare(text.size() - piece.size(), piece.size(), piece) == 0) {
                text.resize(text.size() - piece.size());
                trimmed = true;
            }
        }
    }
    const auto codepoints = text::utf8_to_utf32(text);
    if (std::none_of(codepoints.begin(), codepoints.end(), is_alphanumeric)) {
        return {};
    }
    return text::normalization::prepare_text(
        text, {text::normalization::UnicodeForm::Preserve, text::normalization::Whitespace::Preserve,
               text::normalization::LetterCase::UppercaseFirstChar, text::normalization::Quotes::Preserve,
               add_full_stop ? std::optional(kTerminal) : std::nullopt});
}

}  // namespace engine::community_models::tinyasr
