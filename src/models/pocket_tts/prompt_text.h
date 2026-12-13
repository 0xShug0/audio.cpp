#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

// Shared PocketTTS-family prompt rules. These are checkpoint frontend policy,
// not generic Unicode casing or text normalization.
namespace engine::models::pocket_tts::prompt_text {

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
