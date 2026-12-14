#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>

namespace engine::text {

enum class UnmappedCharacter { Preserve, Remove, Error };

struct AsciiTransliteration {
    UnmappedCharacter unmapped = UnmappedCharacter::Preserve;
    std::map<uint32_t, std::string> overrides;
};

// Overrides take precedence over NFKD folding. By default, characters without
// an ASCII mapping retain their original UTF-8 spelling.
std::string transliterate_ascii(std::string_view input, const AsciiTransliteration & options = {});

}  // namespace engine::text
