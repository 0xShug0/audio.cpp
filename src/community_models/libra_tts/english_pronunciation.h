#pragma once

#include <string>
#include <string_view>
#include <unordered_map>

namespace engine::community_models::libra_tts {

class EnglishPronunciation {
public:
    void load(std::string_view lexicon, std::string_view acronyms);
    std::string apply(std::string_view text) const;

private:
    struct Hint {
        std::string normal;
        std::string possessive;
    };
    std::unordered_map<std::string, Hint> entries_;
    std::unordered_map<std::string, bool> acronyms_;
    size_t longest_ = 0;
};

}  // namespace engine::community_models::libra_tts
