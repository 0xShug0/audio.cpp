#include "engine/framework/text/markup_tags.h"

#include <algorithm>
#include <cctype>

namespace engine::text {

std::string markup_tag_name(std::string_view tag) {
    size_t pos = 1;
    while (pos < tag.size() && std::isspace(static_cast<unsigned char>(tag[pos]))) {
        ++pos;
    }
    if (pos < tag.size() && tag[pos] == '/') {
        ++pos;
    }
    while (pos < tag.size() && std::isspace(static_cast<unsigned char>(tag[pos]))) {
        ++pos;
    }
    const size_t start = pos;
    while (pos < tag.size()) {
        const unsigned char ch = static_cast<unsigned char>(tag[pos]);
        if (!std::isalnum(ch) && tag[pos] != '_' && tag[pos] != '-') {
            break;
        }
        ++pos;
    }
    std::string name(tag.substr(start, pos - start));
    std::transform(name.begin(), name.end(), name.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return name;
}

bool is_closing_markup_tag(std::string_view tag) {
    size_t pos = 1;
    while (pos < tag.size() && std::isspace(static_cast<unsigned char>(tag[pos]))) {
        ++pos;
    }
    return pos < tag.size() && tag[pos] == '/';
}

bool is_self_closing_markup_tag(std::string_view tag) {
    size_t pos = tag.size();
    while (pos > 0 && std::isspace(static_cast<unsigned char>(tag[pos - 1]))) {
        --pos;
    }
    return pos >= 2 && tag[pos - 2] == '/';
}

}  // namespace engine::text
