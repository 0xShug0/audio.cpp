#include "preparation_internal.h"

#include <utf8proc.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace engine::text::normalization {

std::string normalize_unicode(std::string_view text, UnicodeForm form) {
    // ASCII is valid UTF-8 and unchanged by every supported normalization form.
    if (std::all_of(text.begin(), text.end(), [](unsigned char cp) { return cp < 0x80; }))
        return std::string(text);
    utf8proc_option_t flags = UTF8PROC_STABLE;
    if (form == UnicodeForm::NFC) flags = static_cast<utf8proc_option_t>(flags | UTF8PROC_COMPOSE);
    if (form == UnicodeForm::NFD) flags = static_cast<utf8proc_option_t>(flags | UTF8PROC_DECOMPOSE);
    if (form == UnicodeForm::NFKC) flags = static_cast<utf8proc_option_t>(flags | UTF8PROC_COMPOSE | UTF8PROC_COMPAT);
    if (form == UnicodeForm::NFKD) flags = static_cast<utf8proc_option_t>(flags | UTF8PROC_DECOMPOSE | UTF8PROC_COMPAT);
    utf8proc_uint8_t * raw = nullptr;
    const auto count = utf8proc_map(reinterpret_cast<const utf8proc_uint8_t *>(text.data()),
        static_cast<utf8proc_ssize_t>(text.size()), &raw, flags);
    const std::unique_ptr<utf8proc_uint8_t, decltype(&std::free)> owner(raw, &std::free);
    if (count < 0) throw std::invalid_argument("text normalization: " + std::string(utf8proc_errmsg(count)));
    return std::string(reinterpret_cast<const char *>(raw), static_cast<size_t>(count));
}

namespace {

bool space(utf8proc_int32_t cp) {
    if (cp < 0x80) return (cp >= 9 && cp <= 13) || (cp >= 0x1c && cp <= 0x20);
    const auto category = utf8proc_category(cp);
    return cp == 0x85 ||
        category == UTF8PROC_CATEGORY_ZS || category == UTF8PROC_CATEGORY_ZL || category == UTF8PROC_CATEGORY_ZP;
}

size_t content_end(std::string_view text) {
    size_t end = text.size();
    while (end > 0) {
        size_t start = end - 1;
        while (start && (static_cast<unsigned char>(text[start]) & 0xc0) == 0x80) --start;
        utf8proc_int32_t cp = 0;
        if (utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + start),
                             static_cast<utf8proc_ssize_t>(end - start), &cp) < 0)
            throw std::invalid_argument("text preparation: invalid UTF-8 ending");
        if (!space(cp)) break;
        end = start;
    }
    return end;
}

void map_characters(std::string & text, LetterCase letter_case, Quotes quotes) {
    if (letter_case == LetterCase::Preserve && quotes == Quotes::Preserve) return;
    std::string result;
    result.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        utf8proc_int32_t cp = static_cast<unsigned char>(text[i]);
        if (cp < 0x80) ++i;
        else i += utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + i),
                                   static_cast<utf8proc_ssize_t>(text.size() - i), &cp);
        if (quotes == Quotes::Ascii) {
            if (cp == 0x2018 || cp == 0x2019) cp = '\'';
            if (cp == 0x201c || cp == 0x201d) cp = '"';
        }
        if (letter_case == LetterCase::UpperFirst && !space(cp)) {
            cp = utf8proc_toupper(cp);
            letter_case = LetterCase::Preserve;
        } else if (letter_case == LetterCase::Lower) {
            cp = cp < 128 ? (cp >= 'A' && cp <= 'Z' ? cp + 32 : cp) : utf8proc_tolower(cp);
        } else if (letter_case == LetterCase::Upper) {
            cp = cp < 128 ? (cp >= 'a' && cp <= 'z' ? cp - 32 : cp) : utf8proc_toupper(cp);
        }
        if (cp < 128) result += static_cast<char>(cp);
        else {
            utf8proc_uint8_t bytes[4];
            const auto encoded = utf8proc_encode_char(cp, bytes);
            result.append(reinterpret_cast<const char *>(bytes), static_cast<size_t>(encoded));
        }
        if (letter_case == LetterCase::Preserve && quotes == Quotes::Preserve) {
            result.append(text, i);
            break;
        }
    }
    text = std::move(result);
}

void format_whitespace(std::string & text, Whitespace whitespace,
                bool has_left_neighbor, bool has_right_neighbor) {
    if (whitespace == Whitespace::Preserve) return;
    if (whitespace == Whitespace::Trim) {
        if (!has_right_neighbor) text.resize(content_end(text));
        if (!has_left_neighbor) {
            size_t begin = 0;
            while (begin < text.size()) {
                utf8proc_int32_t cp = 0;
                const auto width = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + begin),
                                                    static_cast<utf8proc_ssize_t>(text.size() - begin), &cp);
                if (!space(cp)) break;
                begin += width;
            }
            text.erase(0, begin);
        }
        return;
    }
    bool at_start = !has_left_neighbor;
    bool pending_space = false;
    size_t written = 0, run_begin = 0;
    bool in_run = false, non_space = false, previous_cr = false;
    for (size_t i = 0; i < text.size();) {
        const auto byte = static_cast<unsigned char>(text[i]);
        utf8proc_int32_t cp = byte;
        size_t n = 1;
        if (byte >= 0x80) {
            const auto width = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + i),
                static_cast<utf8proc_ssize_t>(text.size() - i), &cp);
            if (width < 0) throw std::invalid_argument("text normalization: invalid UTF-8 at byte " + std::to_string(i));
            n = static_cast<size_t>(width);
        }
        if (whitespace == Whitespace::CollapseBreaks) {
            if (space(cp)) {
                if (!in_run) run_begin = i;
                in_run = true;
                non_space = non_space || cp != ' ';
            } else {
                if (in_run) {
                    if (non_space) text[written++] = ' ';
                    else {
                        if (written != run_begin) std::memmove(text.data() + written, text.data() + run_begin, i - run_begin);
                        written += i - run_begin;
                    }
                }
                in_run = non_space = false;
                if (written != i) std::memmove(text.data() + written, text.data() + i, n);
                written += n;
            }
        } else if (space(cp)) {
            const bool line = cp == '\n' || cp == '\r' || cp == 0x2028 || cp == 0x2029;
            if (whitespace == Whitespace::PreserveLines && line) {
                if (cp != '\n' || !previous_cr) text[written++] = '\n';
                at_start = true;
                pending_space = false;
            } else pending_space = !at_start;
        } else {
            if (pending_space) text[written++] = ' ';
            pending_space = false;
            if (written != i) std::memmove(text.data() + written, text.data() + i, n);
            written += n;
            at_start = false;
        }
        previous_cr = cp == '\r';
        i += n;
    }
    if (in_run) {
        if (non_space) text[written++] = ' ';
        else {
            const auto n = text.size() - run_begin;
            if (written != run_begin) std::memmove(text.data() + written, text.data() + run_begin, n);
            written += n;
        }
    }
    if (pending_space && has_right_neighbor) text[written++] = ' ';
    text.resize(written);
}

}  // namespace

void format_run(std::string & text, LetterCase letter_case, Whitespace whitespace,
                bool has_left_neighbor, bool has_right_neighbor, Quotes quotes) {
    format_whitespace(text, whitespace, has_left_neighbor, has_right_neighbor);
    if (has_left_neighbor && letter_case == LetterCase::UpperFirst) letter_case = LetterCase::Preserve;
    map_characters(text, letter_case, quotes);
}

void TerminalPunctuation::validate() const {
    if (append.empty()) throw std::invalid_argument("text normalization terminal punctuation cannot be empty");
    for (const auto & mark : accepted) {
        if (mark.empty()) throw std::invalid_argument("text normalization accepted ending cannot be empty");
    }
}

void TerminalPunctuation::apply(std::string & text) const {
    const size_t end = content_end(text);
    if (!end) return;
    const auto ends_with = [&](const std::string & mark) {
        return end >= mark.size() && text.compare(end - mark.size(), mark.size(), mark) == 0;
    };
    if (!ends_with(append) && !std::any_of(accepted.begin(), accepted.end(), ends_with))
        text.insert(end, append);
}

std::string prepare_text(std::string_view text, const PreparationOptions & options) {
    if (options.terminal) options.terminal->validate();
    auto result = normalize_unicode(text, options.unicode);
    format_run(result, options.letter_case, options.whitespace, false, false, options.quotes);
    if (options.terminal) options.terminal->apply(result);
    return result;
}

std::string prepare_text(std::string_view text, LetterCase letter_case) {
    PreparationOptions options;
    options.letter_case = letter_case;
    return prepare_text(text, options);
}

}  // namespace engine::text::normalization
