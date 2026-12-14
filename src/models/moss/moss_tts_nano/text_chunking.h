#pragma once

#include "engine/framework/text/codepoints.h"

#include <stdexcept>
#include <string>
#include <cstdint>
#include <string_view>

namespace engine::models::moss_tts_nano::detail {

// The model's voice-cloning path is tuned for roughly 50-75 text tokens per
// chunk. CJK characters use substantially more tokens than Latin text, so
// CJK-dominant input gets the smaller framework chunk budget.
inline bool is_cjk_codepoint(uint32_t cp) noexcept {
    return text::kana.contains(cp) || text::cjk_extension_a_block.contains(cp) ||
           text::cjk_unified_ideographs_block.contains(cp) || text::hangul_syllables.contains(cp) ||
           text::cjk_compatibility_ideographs_block.contains(cp) || (cp >= 0x20000U && cp <= 0x2EE5FU) ||
           text::cjk_compatibility_ideographs_supplement_block.contains(cp) || (cp >= 0x30000U && cp <= 0x323AFU);
}

inline int64_t default_text_chunk_size(std::string_view text) {
    constexpr int64_t kDefaultTextChunkSize = 256;
    constexpr int64_t kDefaultCjkTextChunkSize = 50;
    size_t cjk = 0;
    size_t other = 0;
    try {
        for (const auto cp : engine::text::utf8_to_utf32(text)) {
            // Preserve the budget heuristic: ASCII alphanumerics and two-byte scalars count as other.
            if (cp < 0x800) other += cp >= 0x80 || engine::text::is_ascii_alnum(cp);
            else cjk += is_cjk_codepoint(cp);
        }
    } catch (const std::invalid_argument & error) {
        throw std::runtime_error(std::string("MOSS-TTS-Nano text: ") + error.what());
    }
    return cjk > other ? kDefaultCjkTextChunkSize : kDefaultTextChunkSize;
}

}  // namespace engine::models::moss_tts_nano::detail
