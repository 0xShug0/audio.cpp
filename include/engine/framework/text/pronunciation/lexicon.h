#pragma once

#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace engine::text {

enum class LexiconFormat {
    CmuIpa,       // whitespace-separated IPA with numbered alternatives
    IpaTsv,       // word, IPA and optional #v entries before vowel sounds
    ArpabetTsv,   // phrase, ARPAbet groups and matching mode
};

struct LexiconConfig {
    enum class Inflection { None, PossessiveBySound, EnglishBySpelling, EnglishArpabet };
    enum class Keys { Exact, AsciiLower, AccentFoldedLower, LatinUpper, ExactThenUpper };
    LexiconFormat format = LexiconFormat::CmuIpa;
    Inflection inflection = Inflection::None;
    Keys keys = Keys::Exact;
};

struct LexiconSources {
    std::string_view dictionary;
    std::string_view overrides{}; // IPA TSV applied after the base IPA TSV
    std::string_view heteronyms{}; // one spelling per line
};

struct PronunciationSpan {
    size_t begin, end; // UTF-8 byte offsets, end exclusive
    enum class Kind { Reading, Unresolved, Literal } kind;
    std::string value;
    std::string punctuation{};
};

class PronunciationLexicon {
public:
    PronunciationLexicon() = default;
    // Sources are parsed and indexed during construction, never retained.
    PronunciationLexicon(LexiconConfig config, LexiconSources sources);
    // Reading spans contain IPA. Preserve gaps between spans from the source.
    std::vector<PronunciationSpan> resolve(std::string_view input) const;

private:
    LexiconConfig config_{};
    using Table = std::unordered_map<std::string, std::string>;
    Table exact_, folded_, exact_possessive_, folded_possessive_;
    Table before_vowel_;
    std::unordered_set<std::string> heteronyms_;

    void load_cmu(std::string_view input);
    void load_ipa(std::string_view input);
    void load_arpabet(std::string_view input);
    std::vector<PronunciationSpan> resolve_words(std::string_view input) const;
    const std::string * lookup(const std::string & key, bool possessive = false) const;
    std::string reading(const std::string & word) const;
    size_t longest_ = 1;
};

} // namespace engine::text
