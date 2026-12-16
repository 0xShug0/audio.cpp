#pragma once

#include "engine/framework/text/codepoints.h"

#include <memory>
#include <string>
#include <string_view>

namespace engine::community_models::libra_tts {

// Libra uses the same character set for language detection, rare token splitting and readings.
inline constexpr bool is_han(uint32_t cp) {
    return (cp >= 0x3400 && cp <= 0x9fff) || text::cjk_compatibility_ideographs_block.contains(cp) || cp == 0x3005;
}

class JapaneseReadings {
public:
    JapaneseReadings();
    ~JapaneseReadings();

    std::string apply(std::string_view text) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::community_models::libra_tts
