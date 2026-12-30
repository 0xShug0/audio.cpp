#include "engine/community_models/zonos3/shared/textnorm.h"

#include "engine/framework/io/text.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/text/preparation.h"
#include "engine/framework/text/TN/frontend.h"
#include "engine/framework/text/TN/languages.h"
#include "engine/framework/text/TN/rules.h"

#if defined(AUDIOCPP_ZONOS3_HAVE_TEXTNORM)
#include "zyphra_textnorm.h"
#endif

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <utility>

namespace engine::models::zonos3 {
namespace {

struct Language {
    std::string_view code;
    std::string_view nemo;  // zyphra-textnorm grammar
};

constexpr std::array<Language, 10> kGrammars{{
    {"en_us", "en"}, {"en_gb", "en"}, {"fr_fr", "fr"}, {"de", "de"}, {"es", "es"},
    {"it", "it"}, {"pt_br", "pt"}, {"ja", "ja"}, {"cmn", "zh"}, {"ko", "ko"},
}};

#if defined(AUDIOCPP_ZONOS3_HAVE_TEXTNORM)
struct TextnormDeleter {
    void operator()(zyphra_textnorm * tn) const noexcept { zyphra_textnorm_delete(tn); }
};

const zyphra_textnorm & normalizer() {
    // ZONOS3's nonverbal markup tags stay as typed.
    static const std::unique_ptr<zyphra_textnorm, TextnormDeleter> tn = [] {
        static constexpr std::string_view tags = "laugh\nbreath\nsigh\ncough\npanting\nshouting\ncrying";
        std::unique_ptr<zyphra_textnorm, TextnormDeleter> out(zyphra_textnorm_new(tags.data(), tags.size()));
        return out;
    }();
    return *tn;
}

std::string take(char * text) {
    const std::unique_ptr<char, decltype(&zyphra_textnorm_free)> owned(text, &zyphra_textnorm_free);
    return owned ? std::string(owned.get()) : std::string();
}
#endif

}  // namespace

std::string zonos3_mini_language(std::string_view language) {
    // generation.languages entries with a null grammar in Zyphra/ZONOS3-Mini-hf.
    static constexpr std::string_view passthrough[] = {
        "ar", "bg", "bn", "cs", "da", "el", "fi", "gu", "he", "hi", "hu", "id",
        "ka", "kn", "ml", "mr", "ms", "nl", "no", "or", "pa", "pl", "ro", "ru",
        "sk", "sv", "ta", "te", "th", "tl", "tr", "uk", "ur", "vi",
    };
    auto code = io::lowercase_ascii(io::trim_ascii_whitespace(std::string(language)));
    std::replace(code.begin(), code.end(), '-', '_');
    for (auto entry : passthrough) {
        if (code == entry) return code;
    }
    return zonos3_language(code);
}

std::string zonos3_language(std::string_view language) {
    const std::string_view code = language == "en" ? "en_us"
        : language == "fr"                          ? "fr_fr"
        : language == "pt"                          ? "pt_br"
        : language == "zh"                          ? "cmn"
                                                    : language;
    for (const auto & entry : kGrammars) {
        if (entry.code == code) return std::string(code);
    }
    throw runtime::InvalidRequestError("zonos3 unsupported language: " + std::string(language));
}

std::string zonos3_collapse_line_breaks(const std::string & text) {
    namespace tn = engine::text::normalization;
    return tn::prepare_text(text, {tn::UnicodeForm::Preserve, tn::Whitespace::CollapseBreaks});
}

bool zonos3_textnorm_linked() {
#if defined(AUDIOCPP_ZONOS3_HAVE_TEXTNORM)
    return true;
#else
    return false;
#endif
}

std::string zonos3_normalize_text(const std::string & text, const std::string & language, bool enabled) {
    if (!enabled) return text;
#if defined(AUDIOCPP_ZONOS3_HAVE_TEXTNORM)
    for (const auto & entry : kGrammars) {
        if (entry.code == language) {
            return take(zyphra_textnorm_normalize(
                &normalizer(), text.data(), text.size(), entry.nemo.data(), entry.nemo.size()));
        }
    }
    return take(zyphra_textnorm_collapse_line_breaks(text.data(), text.size()));
#else
    namespace tn = engine::text::normalization;
    // Preserve the existing Portuguese cleanup until shared TN has a Portuguese pack.
    if (language == "pt_br") return zonos3_collapse_line_breaks(text);
    // Built once and shared across requests.
    static const std::map<std::string_view, tn::Frontend> frontends = [] {
        std::map<std::string_view, tn::Frontend> out;
        for (const auto & entry : kGrammars) {
            if (entry.nemo == "pt" || out.find(entry.nemo) != out.end()) continue;
            auto pack = tn::make_language(entry.nemo);
            pack.add_rules({
                {tn::Protect, 100, R"(</?(?:laugh|breath|sigh|cough|panting|shouting|crying)\s*/?>)"}
            });
            out.try_emplace(entry.nemo, std::move(pack));
        }
        return out;
    }();
    for (const auto & entry : kGrammars) {
        if (entry.code == language) {
            const auto input = tn::normalize_unicode(text, tn::UnicodeForm::NFC);
            return zonos3_collapse_line_breaks(frontends.at(entry.nemo).normalize(input));
        }
    }
    return zonos3_collapse_line_breaks(text);
#endif
}

}  // namespace engine::models::zonos3
