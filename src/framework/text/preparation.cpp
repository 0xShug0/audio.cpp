#include "engine/framework/text/preparation.h"

#include "engine/framework/text/codepoints.h"

#include <utf8proc.h>

#include <algorithm>
#include <cstdlib>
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

size_t trimmed_end(std::string_view text) {
    size_t end = text.size();
    while (end > 0) {
        size_t start = end - 1;
        while (start && end - start < 4 && (static_cast<unsigned char>(text[start]) & 0xc0) == 0x80) --start;
        utf8proc_int32_t cp = 0;
        const auto width = static_cast<utf8proc_ssize_t>(end - start);
        if (utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + start), width, &cp) != width)
            throw std::invalid_argument("text preparation: invalid UTF-8 ending");
        if (!is_extended_whitespace(cp)) break;
        end = start;
    }
    return end;
}

std::u32string uppercase_initial(char32_t cp) {
    if (cp < 128) return {static_cast<char32_t>(cp >= U'a' && cp <= U'z' ? cp - 32 : cp)};
    if (!utf8proc_codepoint_valid(cp)) throw std::invalid_argument("Invalid initial Unicode scalar");
    if (utf8proc_category(cp) != UTF8PROC_CATEGORY_LL && !utf8proc_islower(cp)) return {cp};
    // Simple uppercase misses expansions such as ß -> SS and ﬃ -> FFI.
    utf8proc_int32_t folded[3];
    const auto count = utf8proc_decompose_char(cp, folded, 3, UTF8PROC_CASEFOLD, nullptr);
    if (count <= 1) return {static_cast<char32_t>(utf8proc_toupper(cp))};
    if (count > 3) throw std::runtime_error("unexpected Unicode case expansion");
    std::u32string upper;
    for (int j = 0; j < count; ++j) upper.push_back(utf8proc_toupper(folded[j]));
    return upper;
}

namespace {

std::string format_text(std::string_view input, const PreparationOptions & options) {
    const auto whitespace = options.whitespace;
    auto casing = options.letter_case;
    std::string out;
    out.reserve(input.size());
    size_t content = 0;
    bool pending = false, previous_cr = false;
    for (size_t i = 0; i < input.size();) {
        const size_t start = i;
        utf8proc_int32_t cp = static_cast<unsigned char>(input[i]);
        if (cp < 128) ++i;
        else {
            const auto n = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(input.data() + i),
                                            static_cast<utf8proc_ssize_t>(input.size() - i), &cp);
            if (n < 0) throw std::invalid_argument("text preparation: invalid UTF-8 at byte " + std::to_string(i));
            i += n;
        }
        const auto original = cp;
        if (options.quotes != Quotes::Preserve) {
            const bool single = cp == 0x2018 || cp == 0x2019;
            if (single || cp == '"' || cp == 0x201c || cp == 0x201d)
                cp = options.quotes == Quotes::Space ? ' ' : (single ? '\'' : '"');
        }
        if (is_extended_whitespace(cp)) {
            if (whitespace == Whitespace::CollapseWithoutTrim) {
                if (out.empty() || out.back() != ' ') out += ' ';
                continue;
            }
            if (whitespace == Whitespace::CollapseBreaks) {
                // Keep ordinary spaces until a break replaces the entire run.
                if (cp != ' ' && !pending) {
                    out.resize(content);
                    pending = true;
                }
                if (!pending) out += ' ';
                continue;
            }
            if (whitespace == Whitespace::Collapse || whitespace == Whitespace::PreserveLines) {
                if (whitespace == Whitespace::PreserveLines &&
                    (cp == '\r' || cp == '\n' || cp == 0x2028 || cp == 0x2029)) {
                    if (cp != '\n' || !previous_cr) out += '\n';
                    pending = false;
                } else pending = !out.empty() && out.back() != '\n';
                previous_cr = cp == '\r';
                continue;
            }
            if (whitespace == Whitespace::Trim && out.empty()) continue;
            if (cp < 128) out += static_cast<char>(cp);
            else out.append(input.data() + start, i - start);
            continue;
        }
        previous_cr = false;
        if (pending) {
            out += ' ';
            pending = false;
        }
        if (casing == LetterCase::UppercaseFirstChar) {
            casing = LetterCase::Preserve;
            if (start == 0) {
                for (const auto upper : uppercase_initial(cp)) {
                    utf8proc_uint8_t bytes[4];
                    const auto n = utf8proc_encode_char(upper, bytes);
                    out.append(reinterpret_cast<const char *>(bytes), static_cast<size_t>(n));
                }
                content = out.size();
                continue;
            }
        } else if (casing == LetterCase::Lower) {
            cp = cp < 128 ? (cp >= 'A' && cp <= 'Z' ? cp + 32 : cp) : utf8proc_tolower(cp);
        } else if (casing == LetterCase::Upper) {
            cp = cp < 128 ? (cp >= 'a' && cp <= 'z' ? cp - 32 : cp) : utf8proc_toupper(cp);
        }
        if (cp < 128) out += static_cast<char>(cp);
        else if (cp == original) out.append(input.data() + start, i - start);
        else {
            utf8proc_uint8_t bytes[4];
            const auto n = utf8proc_encode_char(cp, bytes);
            out.append(reinterpret_cast<const char *>(bytes), static_cast<size_t>(n));
        }
        content = out.size();
    }
    if (whitespace == Whitespace::Trim || whitespace == Whitespace::TrimEnd) out.resize(content);
    if (whitespace == Whitespace::CollapseBreaks && pending) out += ' ';
    return out;
}

}  // namespace

void TerminalPunctuation::validate() const {
    if (append.empty()) throw std::invalid_argument("text normalization terminal punctuation cannot be empty");
    for (const auto & mark : accepted) {
        if (mark.empty()) throw std::invalid_argument("text normalization accepted ending cannot be empty");
    }
}

void TerminalPunctuation::apply(std::string & text) const {
    const size_t end = trimmed_end(text);
    if (!end) return;
    const auto ends_with = [&](const std::string & mark) {
        return end >= mark.size() && text.compare(end - mark.size(), mark.size(), mark) == 0;
    };
    if (!ends_with(append) && !std::any_of(accepted.begin(), accepted.end(), ends_with))
        text.insert(end, append);
}

std::string prepare_text(std::string_view text, const PreparationOptions & options) {
    if (options.terminal) options.terminal->validate();
    std::string result;
    if (options.unicode == UnicodeForm::Preserve) {
        result = format_text(text, options);
    } else {
        result = normalize_unicode(text, options.unicode);
        if (options.whitespace != Whitespace::Preserve || options.letter_case != LetterCase::Preserve ||
            options.quotes != Quotes::Preserve)
            result = format_text(result, options);
    }
    if (options.terminal) options.terminal->apply(result);
    return result;
}

std::string prepare_text(std::string_view text, LetterCase letter_case) {
    PreparationOptions options;
    options.letter_case = letter_case;
    return prepare_text(text, options);
}

}  // namespace engine::text::normalization
