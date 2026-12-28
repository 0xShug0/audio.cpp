#pragma once

#include "engine/framework/text/word_segmentation.h"

#include "engine/framework/text/pronunciation/mecab_reader.h"

#include <set>
#include <unordered_map>

namespace engine::text {

struct JapaneseLexicon {
    std::set<std::string> compounds;
    std::unordered_map<std::u32string, std::u32string> kana;
};

std::string japanese_spoken_kana(const std::vector<JapaneseToken> & tokens);

// Narrow IPA preserves individual phone boundaries and cross-word gemination.
// A supplied lexical inventory instead yields word-separated broad IPA.
std::vector<SpeechWord> japanese_ipa_words(const std::vector<JapaneseToken> & tokens);
std::string japanese_ipa_text(std::vector<MecabReader::Token> tokens, const JapaneseLexicon & lexicon);

} // namespace engine::text
