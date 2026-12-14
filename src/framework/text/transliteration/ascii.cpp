#include "engine/framework/text/transliteration/ascii.h"

#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/unicode_normalization.h"

#include <utf8proc.h>

#include <stdexcept>

namespace engine::text {

namespace {
bool is_mark(uint32_t cp) {
    const auto category = utf8proc_category(cp);
    return category == UTF8PROC_CATEGORY_MN || category == UTF8PROC_CATEGORY_MC || category == UTF8PROC_CATEGORY_ME;
}
}  // namespace

std::string transliterate_ascii(std::string_view input, const AsciiTransliteration & options) {
    std::string out;
    out.reserve(input.size());
    const auto chars = utf8_to_utf32(input);
    for (size_t i = 0; i < chars.size(); ++i) {
        const auto cp = chars[i];
        if (const auto it = options.overrides.find(cp); it != options.overrides.end()) {
            out += it->second;
            continue;
        }
        if (cp < 128) {
            out += static_cast<char>(cp);
            continue;
        }

        const auto source = utf32_to_utf8(std::u32string_view(chars).substr(i, 1));
        const auto decomposed = normalization::normalize_unicode(source, normalization::UnicodeForm::NFKD);
        const auto start = out.size();
        // Strip a detached mark only after an ASCII letter in the original input.
        const auto prev = i ? chars[i - 1] : 0;
        bool unmapped = is_mark(cp) && !((prev >= 'A' && prev <= 'Z') || (prev >= 'a' && prev <= 'z'));
        for (const auto part : utf8_to_utf32(decomposed)) {
            if (part < 128) out += static_cast<char>(part);
            else if (!is_mark(part)) unmapped = true;
        }
        if (!unmapped) continue;
        if (options.unmapped == UnmappedCharacter::Error)
            throw std::invalid_argument("no ASCII transliteration for codepoint " + std::to_string(cp));
        if (options.unmapped == UnmappedCharacter::Preserve) {
            out.resize(start);
            out += source;
        }
    }
    return out;
}

}  // namespace engine::text
