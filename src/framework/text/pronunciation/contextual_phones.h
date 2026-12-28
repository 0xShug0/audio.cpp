#pragma once

#include <string>
#include <vector>

namespace engine::text {

std::vector<std::vector<std::string>> align_phone_words(
    const std::vector<std::string> & phones, std::vector<std::vector<std::string>> reference);

} // namespace engine::text
