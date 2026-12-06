#pragma once

#include <string>
#include <string_view>

namespace engine::io {

std::string trim_ascii_whitespace(std::string value);

// A copy of value with A-Z mapped to a-z. Every other byte, UTF-8 included, is copied unchanged, whatever the locale.
std::string lowercase_ascii(std::string_view value);

}  // namespace engine::io
