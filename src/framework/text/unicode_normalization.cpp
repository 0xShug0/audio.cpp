#include "engine/framework/text/unicode_normalization.h"

#include <utf8proc.h>
#include <algorithm>
#include <cstdlib>
#include <memory>
#include <stdexcept>

namespace engine::text::normalization {

std::string normalize_unicode(std::string_view text, UnicodeForm form) {
    // ASCII is valid UTF-8 and unchanged by every supported normalization form.
    if (std::all_of(text.begin(), text.end(), [](unsigned char cp) { return cp < 0x80; }))
        return std::string(text);
    utf8proc_option_t flags = UTF8PROC_STABLE;
    if (form == UnicodeForm::NFC) flags = static_cast<utf8proc_option_t>(flags | UTF8PROC_COMPOSE);
    if (form == UnicodeForm::NFD) flags = static_cast<utf8proc_option_t>(flags | UTF8PROC_DECOMPOSE);
    if (form == UnicodeForm::NFKC) flags = static_cast<utf8proc_option_t>(flags | UTF8PROC_COMPOSE | UTF8PROC_COMPAT);
    if (form == UnicodeForm::NFKD) flags = static_cast<utf8proc_option_t>(flags | UTF8PROC_DECOMPOSE | UTF8PROC_COMPAT);
    utf8proc_uint8_t * raw = nullptr;
    const auto count = utf8proc_map(reinterpret_cast<const utf8proc_uint8_t *>(text.data()),
        static_cast<utf8proc_ssize_t>(text.size()), &raw, flags);
    const std::unique_ptr<utf8proc_uint8_t, decltype(&std::free)> owner(raw, &std::free);
    if (count < 0) throw std::invalid_argument("text normalization: " + std::string(utf8proc_errmsg(count)));
    return std::string(reinterpret_cast<const char *>(raw), static_cast<size_t>(count));
}

}  // namespace engine::text::normalization
