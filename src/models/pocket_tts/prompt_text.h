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

inline text::CodepointReplacement replacement(std::string_view key, const std::string & value) {
    if (text::count_codepoints(key) != 1)
        throw std::invalid_argument("PocketTTS replacement key must be one character");
    const auto cp = text::first_codepoint(key);
    return {{cp, cp}, value};
}

// Both families use Python str.translate: never translate a replacement again.
inline std::u32string prepare_prompt(
    std::string_view input,
    const std::vector<text::CodepointReplacement> & replacements,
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
        value = text::replace_codepoints(value, replacements);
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

inline void capitalize(std::u32string & text, bool skip_openers) {
    const auto start = skip_openers ? text.find_first_not_of(U"\"'“‘([«") : 0;
    if (start == std::u32string::npos) return;
    // Keep the checkpoint's Latin and monotonic Greek repertoire. Wider casing
    // can turn a dedicated token into byte fallback or expand ß into two letters.
    const auto c = text[start];
    if (!(engine::text::ascii_lower.contains(c) || (c >= 0xE0 && c <= 0x137) ||
          (c >= 0x139 && c <= 0x148) || (c >= 0x14A && c <= 0x17E) ||
          c == 0x390 || (c >= 0x3AC && c <= 0x3CE))) return;
    const auto upper = engine::text::normalization::uppercase_initial(c);
    if (upper.size() == 1) text[start] = upper.front();
    else text.replace(start, 1, upper);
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
