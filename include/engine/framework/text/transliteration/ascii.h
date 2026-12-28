#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>

namespace engine::text {

enum class UnmappedCharacter { Preserve, Remove, Error };

struct AsciiMapping {
    uint32_t codepoint;
    const char * ascii;
};

struct AsciiTable {
    const AsciiMapping * entries = nullptr;
    size_t size = 0;

    constexpr AsciiTable() = default;
    template<size_t N>
    constexpr AsciiTable(const AsciiMapping (&values)[N]) : entries(values), size(N) {}
};

struct AsciiTransliteration {
    UnmappedCharacter unmapped = UnmappedCharacter::Preserve;
    std::map<uint32_t, std::string> overrides;
    // A sorted vocabulary table replaces NFKD folding for non-ASCII input.
    AsciiTable table{};
};

// Overrides take precedence over NFKD folding. By default, characters without
// an ASCII mapping retain their original UTF-8 spelling.
std::string transliterate_ascii(std::string_view input, const AsciiTransliteration & options = {});

}  // namespace engine::text
