#pragma once

#include <utf8proc.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace engine::tokenizers {
namespace detail {

struct Character {
    size_t byte = 0;
    utf8proc_int32_t codepoint = 0;
    utf8proc_category_t category = UTF8PROC_CATEGORY_CN;
    bool letter() const { return category >= UTF8PROC_CATEGORY_LU && category <= UTF8PROC_CATEGORY_LO; }
    bool number() const { return category >= UTF8PROC_CATEGORY_ND && category <= UTF8PROC_CATEGORY_NO; }
    bool mark() const { return category >= UTF8PROC_CATEGORY_MN && category <= UTF8PROC_CATEGORY_ME; }
    bool upper_run() const {
        return category == UTF8PROC_CATEGORY_LU || category == UTF8PROC_CATEGORY_LT ||
            category == UTF8PROC_CATEGORY_LM || category == UTF8PROC_CATEGORY_LO || mark();
    }
    bool lower_run() const {
        return category == UTF8PROC_CATEGORY_LL || category == UTF8PROC_CATEGORY_LM ||
            category == UTF8PROC_CATEGORY_LO || mark();
    }
    bool newline() const { return codepoint == '\r' || codepoint == '\n'; }
    bool whitespace() const {
        return (codepoint >= 9 && codepoint <= 13) || codepoint == 0x85 ||
            category == UTF8PROC_CATEGORY_ZS || category == UTF8PROC_CATEGORY_ZL || category == UTF8PROC_CATEGORY_ZP;
    }
    bool prefix() const { return !newline() && !letter() && !number(); }
    bool punctuation_run() const { return !whitespace() && !letter() && !number(); }
};

inline std::string byte_encode(const std::string & text) {
    std::string encoded;
    for (const unsigned char byte : text) {
        // GPT-2 ByteLevel alphabet: visible Latin-1 bytes keep their codepoint;
        // the remaining bytes map, in byte order, to U+0100 through U+0143.
        const auto codepoint = byte <= 32 ? 256 + byte
            : byte >= 127 && byte <= 160 ? 162 + byte
            : byte == 173 ? 323 : byte;
        utf8proc_uint8_t buffer[4];
        const auto count = utf8proc_encode_char(codepoint, buffer);
        encoded.append(reinterpret_cast<const char *>(buffer), static_cast<size_t>(count));
    }
    return encoded;
}

}  // namespace detail

// tokenizer.json's newer Tekken expression, in alternative order:
// [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|
// [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|
// \p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
// Exact categories matter for combining marks and non-ASCII case transitions.
inline std::vector<std::string> split_tekken(const std::string & text) {
    std::vector<detail::Character> chars;
    for (size_t offset = 0; offset < text.size();) {
        utf8proc_int32_t codepoint = 0;
        const auto consumed = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + offset),
            static_cast<utf8proc_ssize_t>(text.size() - offset), &codepoint);
        if (consumed <= 0) throw std::runtime_error("Tekken tokenizer input contains invalid UTF-8");
        chars.push_back({offset, codepoint, utf8proc_category(codepoint)});
        offset += static_cast<size_t>(consumed);
    }
    const auto size = chars.size();
    auto lower_end = [&](size_t begin) {
        while (begin < size && chars[begin].lower_run()) ++begin;
        return begin;
    };
    auto letter_alternative = [&](size_t begin, bool first) -> size_t {
        size_t upper_end = begin;
        while (upper_end < size && chars[upper_end].upper_run()) ++upper_end;
        if (!first) return upper_end > begin ? lower_end(upper_end) : begin;
        const auto end = lower_end(upper_end);
        if (end > upper_end) return end;
        // The greedy upper run backtracks to the last place where lower+ can
        // match. Marks and caseless letters belong to both classes.
        while (upper_end > begin) {
            --upper_end;
            if (chars[upper_end].lower_run()) return lower_end(upper_end);
        }
        return begin;
    };
    std::vector<std::string> pieces;
    for (size_t pos = 0; pos < size;) {
        size_t end = pos;
        for (const bool first : {true, false}) {
            if (chars[pos].prefix() && pos + 1 < size) {
                const auto candidate = letter_alternative(pos + 1, first);
                if (candidate > pos + 1) end = candidate;
            }
            if (end == pos) end = letter_alternative(pos, first);
            if (end > pos) break;
        }
        if (end == pos && chars[pos].number()) end = pos + 1;
        if (end == pos) {
            size_t begin = pos + (chars[pos].codepoint == ' ' ? 1 : 0);
            end = begin;
            while (end < size && chars[end].punctuation_run()) ++end;
            if (end > begin) {
                while (end < size && (chars[end].newline() || chars[end].codepoint == '/')) ++end;
            } else end = pos;
        }
        if (end == pos && chars[pos].whitespace()) {
            size_t whitespace_end = pos;
            size_t last_newline = pos;
            while (whitespace_end < size && chars[whitespace_end].whitespace()) {
                if (chars[whitespace_end].newline()) last_newline = whitespace_end + 1;
                ++whitespace_end;
            }
            if (last_newline > pos) end = last_newline;
            else if (whitespace_end < size && whitespace_end - pos > 1) end = whitespace_end - 1;
            else end = whitespace_end;
        }
        if (end == pos) end = pos + 1;
        const auto end_byte = end < size ? chars[end].byte : text.size();
        pieces.push_back(detail::byte_encode(text.substr(chars[pos].byte, end_byte - chars[pos].byte)));
        pos = end;
    }
    return pieces;
}

}  // namespace engine::tokenizers
