#pragma once

#include <string>
#include <string_view>

namespace engine::text::normalization {

enum class UnicodeForm { Preserve, NFC, NFD, NFKC, NFKD };
std::string normalize_unicode(std::string_view text, UnicodeForm form);

}  // namespace engine::text::normalization
