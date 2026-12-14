#pragma once

#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/preparation.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Shared PocketTTS-family prompt rules. These are checkpoint frontend policy,
// not generic Unicode casing or text normalization.
namespace engine::models::pocket_tts::prompt_text {

inline std::string translate_characters(
    std::string_view value,
    const std::vector<std::pair<std::string, std::string>> & replacements) {
    // Single-scalar UTF-8 keys cannot match inside another valid character.
    std::string starts;
    for (const auto & [from, to] : replacements) {
        if (text::count_codepoints(from) != 1) throw std::invalid_argument("PocketTTS replacement key must be one character");
        starts += from.front();
    }
    std::string translated;
    translated.reserve(value.size());
    size_t start = 0;
    for (size_t i = value.find_first_of(starts); i != value.npos; i = value.find_first_of(starts, i)) {
        const auto match = std::find_if(replacements.begin(), replacements.end(), [&](const auto & entry) {
            return value.compare(i, entry.first.size(), entry.first) == 0;
        });
        if (match == replacements.end()) {
            ++i;
            continue;
        }
        translated.append(value.substr(start, i - start));
        translated += match->second;
        i += match->first.size();
        start = i;
    }
    translated.append(value.substr(start));
    return translated;
}

// Both families use Python str.translate: never translate a replacement again.
inline std::u32string prepare_prompt(
    std::string_view input,
    const std::vector<std::pair<std::string, std::string>> & replacements,
    bool remove_semicolons) {
    namespace prep = engine::text::normalization;
    auto value = prep::prepare_text(input, {prep::UnicodeForm::Preserve, prep::Whitespace::Trim});
    if (replacements.empty()) {
        // Without replacements the reference keeps internal tabs and non-ASCII spaces.
        // Python replaces non-overlapping pairs once, so four spaces become two.
        size_t written = 0;
        bool unpaired_space = false;
        for (auto ch : value) {
            if (ch == '\r' || ch == '\n') ch = ' ';
            if (ch != ' ' || !unpaired_space) value[written++] = ch;
            unpaired_space = ch == ' ' && !unpaired_space;
        }
        value.resize(written);
    } else {
        value = translate_characters(value, replacements);
        value = prep::prepare_text(value, {prep::UnicodeForm::Preserve});
    }
    if (value.empty()) throw std::runtime_error("PocketTTS text prompt cannot be empty");
    auto result = text::utf8_to_utf32(value);
    if (!replacements.empty()) {
        // Removing quotes can leave a stray comma after a sentence ending.
        size_t written = 0;
        for (size_t i = 0; i < result.size();) {
            const auto mark = result[i++];
            result[written++] = mark;
            if (mark != U'.' && mark != U'!' && mark != U'?' && mark != U'…') continue;
            size_t next = i;
            if (next < result.size() && result[next] == U' ') ++next;
            if (next < result.size() &&
                (result[next] == U',' || result[next] == U';' || result[next] == U':')) i = next + 1;
        }
        result.resize(written);
    }
    if (remove_semicolons) std::replace(result.begin(), result.end(), U';', U',');
    return result;
}

inline std::string finish_prompt(std::u32string_view text, bool pad, bool * short_prompt) {
    auto result = engine::text::utf32_to_utf8(text);
    if (!pad && !short_prompt) return result;
    int words = 0;
    bool in_word = false;
    for (const auto cp : text) {
        const bool space = engine::text::is_extended_whitespace(cp);
        if (!space && !in_word && ++words == 5) break;
        in_word = !space;
    }
    if (short_prompt) *short_prompt = words < 5;
    if (pad && words < 5) result.insert(0, 8, ' ');
    return result;
}

inline uint32_t latin_uppercase(uint32_t value) {
    if (value >= 'a' && value <= 'z') {
        return value - 0x20;
    }
    if (value >= 0x00E0 && value <= 0x00FE && value != 0x00F7) {
        return value - 0x20;
    }
    if (value == 0x00FF) {
        return 0x0178;
    }
    if (value == 0x0131) {
        return 'I';
    }
    const bool even_upper = (value >= 0x0100 && value <= 0x012F) || (value >= 0x0132 && value <= 0x0137) ||
        (value >= 0x014A && value <= 0x0177);
    if (even_upper && (value & 1U) == 1U) {
        return value - 1;
    }
    const bool odd_upper = (value >= 0x0139 && value <= 0x0148) || (value >= 0x0179 && value <= 0x017E);
    if (odd_upper && (value & 1U) == 0U) {
        return value - 1;
    }
    return 0;
}

// str.upper() of a lowercase modern (monotonic) Greek letter, or an empty sequence when it has none.
// ΐ and ΰ have no precomposed capital: Python spells them as three code points.
inline std::u32string greek_uppercase(uint32_t value) {
    if (value == 0x0390) {
        return {0x0399, 0x0308, 0x0301};
    }
    if (value == 0x03B0) {
        return {0x03A5, 0x0308, 0x0301};
    }
    if (value == 0x03C2) {
        return std::u32string(1, static_cast<char32_t>(0x03A3));
    }
    if ((value >= 0x03B1 && value <= 0x03C1) || (value >= 0x03C3 && value <= 0x03CB)) {
        return std::u32string(1, static_cast<char32_t>(value - 0x20));
    }
    if (value == 0x03AC) {
        return std::u32string(1, static_cast<char32_t>(0x0386));
    }
    if (value >= 0x03AD && value <= 0x03AF) {
        return std::u32string(1, static_cast<char32_t>(value - 0x25));
    }
    if (value == 0x03CC) {
        return std::u32string(1, static_cast<char32_t>(0x038C));
    }
    if (value == 0x03CD || value == 0x03CE) {
        return std::u32string(1, static_cast<char32_t>(value - 0x3F));
    }
    return {};
}

inline void capitalize(std::u32string & text, bool skip_openers) {
    const auto start = skip_openers ? text.find_first_not_of(U"\"'“‘([«") : 0;
    if (start == std::u32string::npos) return;
    if (const auto upper = latin_uppercase(text[start]); upper != 0) {
        text[start] = upper;
    } else if (const auto greek = greek_uppercase(text[start]); !greek.empty()) {
        text.replace(start, 1, greek);
    }
}

inline void ensure_terminal_punctuation(std::u32string & text) {
    std::size_t core_end = text.size();
    char32_t terminal = 0;
    while (core_end > 0) {
        terminal = text[core_end - 1];
        if (terminal != U'"' && terminal != U'\'' && terminal != U')' && terminal != U']' &&
            terminal != U'”' && terminal != U'’' && terminal != U'»' && terminal != U' ') {
            break;
        }
        --core_end;
    }
    if (core_end == 0 || terminal == U'.' || terminal == U'!' || terminal == U'?' || terminal == U'…') {
        return;
    }
    std::size_t weak_end = core_end;
    while (weak_end > 0) {
        const auto value = text[weak_end - 1];
        if (value != U',' && value != U';' && value != U':' && value != U'-' &&
            value != U'–' && value != U'—' && value != U' ') {
            break;
        }
        --weak_end;
    }
    if (weak_end < core_end) {
        auto closers = text.substr(core_end);
        const auto begin = closers.find_first_not_of(U' ');
        const auto end = closers.find_last_not_of(U' ');
        text.resize(weak_end);
        text.push_back(U'.');
        if (begin != std::u32string::npos) text.append(closers, begin, end - begin + 1);
    } else {
        text.push_back(U'.');
    }
}

}  // namespace engine::models::pocket_tts::prompt_text
