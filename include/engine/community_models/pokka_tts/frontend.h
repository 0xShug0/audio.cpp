#pragma once

#include "engine/community_models/pokka_tts/assets.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace engine::io::json {
class Value;
}

namespace engine::tokenizers {
class LlamaBpeTokenizer;
}

namespace engine::community_models::pokka_tts {

// Pokka's English text-to-token path (rust/pokka-core/src/frontend.rs encode_en)
// in four stages: dictionary loading (EnglishLexicon::load), lexical resolution
// (resolve_english), phoneme conversion (EnglishPhones) and token emission
// (EnglishFrontend::encode). Lexicon words become <en:X> phoneme tokens and
// everything else stays literal byte-level BPE.

// One misaki-derived English lexicon (upstream assets/en_us.json / en_gb.json).
struct EnglishLexicon {
    std::unordered_map<std::string, std::string> ipa;     // word (or multi-word key) -> misaki IPA
    std::unordered_set<std::string> heteronyms;           // entries that need a POS tag to resolve
    std::unordered_map<std::string, std::string> phrases; // lowercased multi-word idioms -> IPA

    static EnglishLexicon load(const std::filesystem::path & path);
    static EnglishLexicon parse(const io::json::Value & root);

    // One word, as upstream en_entry: exact, then lowercase, peeling 's / 'll / 'd / 've;
    // a hyphenated compound resolves part by part. Heteronyms stay unresolved, which
    // is what upstream does without its POS tagger asset.
    std::optional<std::string> lookup(std::string_view word) const;
};

// The checkpoint's <en:X> phoneme tokens.
class EnglishPhones {
public:
    explicit EnglishPhones(const std::unordered_map<std::string, int32_t> & tokens);

    bool contains(char32_t symbol) const { return ids_.count(symbol) != 0; }
    // Misaki IPA to ids. A space becomes the literal space ids; unknown symbols are dropped.
    std::vector<int32_t> ids(std::string_view ipa, const std::vector<int32_t> & space) const;
    // Inline override IPA (standard IPA or misaki shorthand) in misaki symbols, as
    // upstream canonicalize_en_ipa, or nothing when a symbol has no token.
    std::optional<std::string> canonicalize(std::string_view raw) const;

private:
    std::unordered_map<char32_t, int32_t> ids_;
};

// A span of normalized text: literal text for BPE, or misaki IPA for phoneme tokens.
struct EnglishPiece {
    enum class Kind { Literal, Phonemes };
    Kind kind;
    std::string text;
};

// Lexical resolution: inline `[word](/ipa/)` overrides, then 3- and 2-word
// phrases, then single words. Unresolved text stays literal.
std::vector<EnglishPiece> resolve_english(std::string_view normalized, const EnglishLexicon & lexicon,
                                          const EnglishPhones & phones);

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
    std::shared_ptr<tokenizers::LlamaBpeTokenizer> tokenizer_;
    EnglishLexicon us_;
    EnglishLexicon gb_;
    EnglishPhones phones_;
    std::vector<int32_t> space_ids_;
    int32_t lang_token_ = 0;
    std::unordered_map<std::string, int32_t> variety_tokens_;
};

// The regex `\[[^\[\]]+\]\(/[^/]+/\)|<[^>\s]{1,32}>|[L]+(?:['-][L]+)*|[^L\[<]+|.` with
// L = A-Za-zÀ-ÖØ-öø-ÿ, applied leftmost-first (upstream tokenize_latin_items).
std::vector<std::string_view> split_latin_items(std::string_view text);

}  // namespace engine::community_models::pokka_tts
