#include "engine/models/supertonic/tokenizer_text.h"
#include "engine/framework/text/codepoints.h"

#include "engine/framework/text/TN/frontend.h"
#include "engine/framework/text/text_normalization.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace engine::models::supertonic {
namespace prep = engine::text::normalization;
namespace {

const std::unordered_set<std::string> kLanguages = {
    "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr", "hu",
    "id", "it", "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi", "na",
};

std::shared_ptr<const SupertonicAssets> require_assets(std::shared_ptr<const SupertonicAssets> assets) {
    if (assets == nullptr) {
        throw std::runtime_error("Supertonic tokenizer requires assets");
    }
    return assets;
}

// Supertonic excludes these symbol and emoji ranges before tokenization.
const std::vector<text::CodepointRange> kExcludedRanges{
    {0x2600, 0x27BF}, {0x1F1E6, 0x1F1FF}, {0x1F300, 0x1F64F}, {0x1F680, 0x1FAFF},
};

}  // namespace

SupertonicTextTokenizer::SupertonicTextTokenizer(std::shared_ptr<const SupertonicAssets> assets)
    : assets_(require_assets(std::move(assets))) {}

SupertonicTextInputs SupertonicTextTokenizer::encode(const std::string & text, const std::string & language) const {
    const auto processed = preprocess(text, language);
    const auto codepoints = engine::text::decode_codepoints(processed);
    SupertonicTextInputs out;
    out.length = static_cast<int64_t>(codepoints.size());
    out.ids.reserve(codepoints.size());
    out.mask.assign(codepoints.size(), 1.0F);
    for (const uint32_t codepoint : codepoints) {
        const auto it = assets_->unicode_indexer.find(codepoint);
        if (it == assets_->unicode_indexer.end()) {
            throw std::runtime_error("Supertonic unicode indexer has no entry for codepoint " + std::to_string(codepoint));
        }
        out.ids.push_back(it->second);
    }
    return out;
}

std::string SupertonicTextTokenizer::preprocess(const std::string & text, const std::string & language) const {
    if (kLanguages.find(language) == kLanguages.end()) {
        throw std::runtime_error("invalid Supertonic language: " + language);
    }
    // Like the reference, normalize first: full-width punctuation and spaces are plain ASCII
    // by the time the replacements and the final period check run. Emoji are dropped next.
    const auto prepared = prep::prepare_text(text, {prep::UnicodeForm::NFKD, prep::Whitespace::Preserve,
                                                     prep::LetterCase::Preserve, prep::Quotes::Ascii});
    auto result = text::utf32_to_utf8(text::filter_codepoints(prepared, kExcludedRanges, text::CodepointFilter::Exclude));
    // The tokenizer's symbol and expression substitutions can introduce spaces.
    static constexpr std::pair<const char *, const char *> replacements[] = {
        {"–", "-"}, {"—", "-"}, {"_", " "}, {"`", "'"},
        {"[", " "}, {"]", " "}, {"|", " "}, {"/", " "}, {"#", " "}, {"→", " "}, {"←", " "},
        {"©", ""}, {"\\", ""},
    };
    for (const auto & [from, to] : replacements)
        result = engine::text::replace_all(std::move(result), from, to);
    // The multilingual checkpoint reads digits directly. Only these expressions
    // are verbalized by the original frontend, independent of the language tag.
    static const prep::Frontend expressions(prep::Language{"und", {
        {prep::Regex, 1, "@", " at "},
        {prep::Regex, 1, R"(e\.g\.,)", "for example, "},
        {prep::Regex, 1, R"(i\.e\.,)", "that is, "},
    }});
    if (result.find_first_of("@,") != std::string::npos) result = expressions.normalize(result);
    static constexpr std::pair<const char *, const char *> spacing[] = {
        {" ,", ","}, {" .", "."}, {" !", "!"}, {" ?", "?"}, {" ;", ";"}, {" :", ":"}, {" '", "'"},
    };
    for (const auto & [from, to] : spacing)
        result = engine::text::replace_all(std::move(result), from, to);
    result.erase(std::unique(result.begin(), result.end(), [](char a, char b) {
        return a == b && (a == '"' || a == '\'');
    }), result.end());

    static const prep::PreparationOptions finish{
        prep::UnicodeForm::Preserve, prep::Whitespace::Collapse, prep::LetterCase::Preserve, prep::Quotes::Preserve,
        prep::TerminalPunctuation{".", {"!", "?", ";", ":", ",", "'", "\"", ")", "]", "}", "…", "。", "」", "』", "】", "〉", "》", "›", "»"}}};
    result = prep::prepare_text(result, finish);
    if (result.empty()) result = ".";
    return "<" + language + ">" + result + "</" + language + ">";
}

}  // namespace engine::models::supertonic
