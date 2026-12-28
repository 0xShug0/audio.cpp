#pragma once

#include "engine/framework/text/pronunciation/lexicon.h"

#include <string>
#include <string_view>
#include <unordered_map>

namespace engine::community_models::libra_tts {

class EnglishPronunciation {
public:
    void load(std::string_view lexicon, std::string_view acronyms);
    std::string apply(std::string_view text) const;

private:
    text::PronunciationLexicon lexicon_;
    std::unordered_map<std::string, bool> acronyms_;
};

}  // namespace engine::community_models::libra_tts
