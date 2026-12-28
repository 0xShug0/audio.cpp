#include "engine/framework/text/transliteration/korean_hangul.h"

#include <utf8proc.h>
#include <array>
#include <stdexcept>
#include <vector>

namespace engine::text {
namespace {
constexpr std::array<std::string_view, 19> initials = {
    "g", "kk", "n", "d", "tt", "l", "m", "b", "pp", "s", "ss", "", "j", "jj", "ch", "k", "t", "p", "h"};
constexpr std::array<std::string_view, 21> vowels = {
    "a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae", "oe", "yo", "u", "wo", "we", "wi", "yu", "eu", "ui", "i"};
constexpr std::array<std::string_view, 28> finals = {
    "", "g", "kk", "gs", "n", "nj", "nh", "d", "l", "lg", "lm", "lb", "ls", "lt", "lp", "lh", "m", "b", "bs", "s", "ss", "ng", "j", "ch", "k", "t", "p", "h"};
constexpr std::array<int, 19> compatibility_initials = {
    0x3131,0x3132,0x3134,0x3137,0x3138,0x3139,0x3141,0x3142,0x3143,0x3145,0x3146,0x3147,0x3148,0x3149,0x314a,0x314b,0x314c,0x314d,0x314e};
constexpr std::array<int, 28> compatibility_finals = {
    0,0x3131,0x3132,0x3133,0x3134,0x3135,0x3136,0x3137,0x3139,0x313a,0x313b,0x313c,0x313d,0x313e,0x313f,0x3140,0x3141,0x3142,0x3144,0x3145,0x3146,0x3147,0x3148,0x314a,0x314b,0x314c,0x314d,0x314e};

std::vector<int> decode(std::string_view text) {
    std::vector<int> result;
    for (size_t offset = 0; offset < text.size();) {
        utf8proc_int32_t cp;
        const auto width = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + offset),
                                           static_cast<utf8proc_ssize_t>(text.size() - offset), &cp);
        if (width < 0) throw std::invalid_argument("Korean Hangul conversion: malformed UTF-8 at byte " + std::to_string(offset));
        result.push_back(cp);
        offset += static_cast<size_t>(width);
    }
    return result;
}
void append(std::string &out, int cp) {
    utf8proc_uint8_t bytes[4];
    const auto count = utf8proc_encode_char(cp, bytes);
    out.append(reinterpret_cast<const char *>(bytes), static_cast<size_t>(count));
}
bool syllable(int cp) { return cp >= 0xac00 && cp <= 0xd7a3; }

// A boundary is ambiguous if its consonants have more than one possible
// coda/onset split. As in the academic reference, an empty onset is handled
// separately, and is not a candidate suffix in this table.
const std::array<std::array<bool, 19>, 28> & ambiguous_boundaries() {
    static const auto table = [] {
        std::array<std::array<bool, 19>, 28> result{};
        for (size_t t = 0; t < finals.size(); ++t) {
            for (size_t l = 0; l < initials.size(); ++l) {
                const std::string combined = std::string(finals[t]) + std::string(initials[l]);
                int matches = 0;
                for (size_t split = 0; split < combined.size(); ++split) {
                    const std::string_view view(combined);
                    bool head = false, tail = false;
                    for (auto value : finals) head |= value == view.substr(0, split);
                    for (auto value : initials) tail |= value == view.substr(split);
                    if (head && tail) ++matches;
                }
                result[t][l] = matches > 1;
            }
        }
        return result;
    }();
    return table;
}
template<class Codepoints>
std::string decompose(const Codepoints & text, JamoOffsets offsets, HangulJamoForm form) {
    std::string out;
    for (int cp : text) {
        if (syllable(cp)) {
            const int index = cp - 0xac00;
            const int l = index / 588, v = index % 588 / 28, t = index % 28;
            if (form == HangulJamoForm::Conjoining) {
                append(out, offsets.initial + l); append(out, offsets.vowel + v);
                if (t) append(out, offsets.final + t);
            } else {
                append(out, compatibility_initials[l]); append(out, 0x314f + v);
                if (t) append(out, compatibility_finals[t]);
            }
        } else {
            if (form == HangulJamoForm::Compatibility) {
                if (cp >= 0x1100 && cp <= 0x1112) cp = compatibility_initials[cp - 0x1100];
                else if (cp >= 0x1161 && cp <= 0x1175) cp = 0x314f + cp - 0x1161;
                else if (cp >= 0x11a8 && cp <= 0x11c2) cp = compatibility_finals[cp - 0x11a7];
            }
            append(out, cp);
        }
    }
    return out;
}

} // namespace

std::string hangul_to_jamo(std::string_view text, HangulJamoForm form) {
    if (form != HangulJamoForm::Conjoining && form != HangulJamoForm::Compatibility)
        throw std::invalid_argument("Korean Hangul conversion: unknown Jamo form");
    return decompose(decode(text), {0x1100, 0x1161, 0x11a7}, form);
}

std::string hangul_to_jamo(std::u32string_view text, JamoOffsets offsets) {
    return decompose(text, offsets, HangulJamoForm::Conjoining);
}

std::string hangul_to_latin(std::string_view text) {
    const auto input = decode(text);
    std::string out;
    int previous_final = -1;
    for (size_t i = 0; i < input.size(); ++i) {
        int cp = input[i];
        // Compose only canonical modern Hangul, leaving all other scripts intact.
        if (cp >= 0x1100 && cp <= 0x1112 && i + 1 < input.size() &&
            input[i + 1] >= 0x1161 && input[i + 1] <= 0x1175) {
            cp = 0xac00 + (cp - 0x1100) * 588 + (input[++i] - 0x1161) * 28;
        }
        if (syllable(cp) && (cp - 0xac00) % 28 == 0 && i + 1 < input.size() &&
            input[i + 1] >= 0x11a8 && input[i + 1] <= 0x11c2) cp += input[++i] - 0x11a7;
        if (!syllable(cp)) { append(out, cp); previous_final = -1; continue; }
        const int index = cp - 0xac00;
        const int l = index / 588, v = index % 588 / 28, t = index % 28;
        if (previous_final >= 0 && (l == 11 || ambiguous_boundaries()[previous_final][l])) out += '-';
        out.append(initials[l]); out.append(vowels[v]); out.append(finals[t]);
        previous_final = t;
    }
    return out;
}
} // namespace engine::text
