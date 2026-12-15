#include "engine/framework/io/text.h"

#include <algorithm>
#include <cctype>

namespace engine::io {

std::string trim_ascii_whitespace(std::string value) {
    auto is_space = [](unsigned char ch) { return std::isspace(ch) != 0; };
    value.erase(
        value.begin(),
        std::find_if(
            value.begin(),
            value.end(),
            [&](char ch) { return !is_space(static_cast<unsigned char>(ch)); }));
    value.erase(
        std::find_if(
            value.rbegin(),
            value.rend(),
            [&](char ch) { return !is_space(static_cast<unsigned char>(ch)); })
            .base(),
        value.end());
    return value;
}

std::string lowercase_ascii(std::string_view value) {
    // Keep ASCII identifiers locale-independent. Under tr_TR.UTF-8, byte-wise
    // std::tolower maps the Italian language code "IT" to "It" instead of "it".
    std::string out(value);
    for (char & ch : out) {
        if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<char>(ch + ('a' - 'A'));
        }
    }
    return out;
}

}  // namespace engine::io
