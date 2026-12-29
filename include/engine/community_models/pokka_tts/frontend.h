#pragma once

#include "engine/community_models/pokka_tts/assets.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace engine::tokenizers {
class LlamaBpeTokenizer;
}

namespace engine::community_models::pokka_tts {

// One misaki-derived English lexicon (upstream assets/en_us.json / en_gb.json).
struct EnglishLexicon {
    std::unordered_map<std::string, std::string> ipa;     // word (or multi-word key) -> misaki IPA
    std::unordered_set<std::string> heteronyms;           // entries that need a POS tag to resolve
    std::unordered_map<std::string, std::string> phrases; // lowercased multi-word idioms -> IPA

    static EnglishLexicon load(const std::filesystem::path & path);
};

// Pokka's English text-to-token path (rust/pokka-core/src/frontend.rs encode_en):
// lexicon words become <en:X> phoneme tokens, everything else stays literal
// byte-level BPE. Heteronyms are kept literal, which is what upstream does
// without its POS tagger asset.
class EnglishFrontend {
public:
    explicit EnglishFrontend(const PokkaAssets & assets);
    ~EnglishFrontend();

    // Text normalization before encoding (numbers, symbols, Unicode NFC).
    std::string normalize(std::string_view text) const;
    // [<|lang:en|>, optional <|var:..|>, body...] for already normalized text.
    std::vector<int32_t> encode(std::string_view normalized, const std::string & variety) const;
    // Literal byte-level BPE, as upstream BpeTokenizer::encode_literal.
    std::vector<int32_t> encode_literal(std::string_view text) const;

private:
    std::vector<int32_t> phoneme_ids(std::string_view ipa) const;
    bool lookup(std::string_view word, const EnglishLexicon & lexicon, std::string & ipa) const;

    std::shared_ptr<tokenizers::LlamaBpeTokenizer> tokenizer_;
    EnglishLexicon us_;
    EnglishLexicon gb_;
    std::unordered_map<char32_t, int32_t> phones_;
    std::vector<int32_t> space_ids_;
    int32_t lang_token_ = 0;
    std::unordered_map<std::string, int32_t> variety_tokens_;
};

// The regex `\[[^\[\]]+\]\(/[^/]+/\)|<[^>\s]{1,32}>|[L]+(?:['-][L]+)*|[^L\[<]+|.` with
// L = A-Za-zÀ-ÖØ-öø-ÿ, applied leftmost-first (upstream tokenize_latin_items).
std::vector<std::string_view> split_latin_items(std::string_view text);

}  // namespace engine::community_models::pokka_tts
