// Run the original corpus unchanged. Its direct Unicode decomposition calls
// use the new frontend; Supertonic cleanup cases use the adapter below. Its
// language wrapper/indexer mapping remain outside the shared normalizer.
#include "engine/framework/text/normalization/languages.h"
#include "engine/framework/text/normalization/text_rules.h"
#include "engine/framework/text/unicode_normalization.h"
#include "engine/framework/debug/trace.h"
#include "engine/models/supertonic/tokenizer_text.h"
#include <utf8proc.h>

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace tn = engine::text::normalization;
namespace {
std::vector<uint32_t> decode(std::string_view text) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < text.size();) {
        utf8proc_int32_t cp = 0;
        const auto n = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + i), static_cast<utf8proc_ssize_t>(text.size() - i), &cp);
        if (n < 0) throw std::invalid_argument("invalid UTF-8 in normalization test adapter");
        out.push_back(static_cast<uint32_t>(cp));
        i += static_cast<size_t>(n);
    }
    return out;
}
std::string encode(const std::vector<uint32_t> & values) {
    std::string out;
    for (const auto cp : values) {
        utf8proc_uint8_t bytes[4];
        const auto size = utf8proc_encode_char(static_cast<utf8proc_int32_t>(cp), bytes);
        out.append(reinterpret_cast<const char *>(bytes), static_cast<size_t>(size));
    }
    return out;
}
const tn::Frontend & unicode_frontend(tn::UnicodeForm form) {
    static const tn::Frontend nfkd({"und", {}, {}}, {tn::UnicodeForm::NFKD, tn::Whitespace::Preserve});
    static const tn::Frontend nfd({"und", {}, {}}, {tn::UnicodeForm::NFD, tn::Whitespace::Preserve});
    return form == tn::UnicodeForm::NFKD ? nfkd : nfd;
}

const tn::Frontend & unicode_cleanup_frontend() {
    static const tn::Frontend frontend = [] {
        tn::Language language{"und", {tn::pictograph_rule("pictographs", 100)}, {}};
        auto punctuation = tn::punctuation_rule("punctuation", 0);
        punctuation.phase = tn::RulePhase::Format;
        language.rules.push_back(std::move(punctuation));
        tn::Options options;
        options.unicode = tn::UnicodeForm::NFKD;
        options.terminal = tn::TerminalPunctuation{".", {".", "!", "?", ";", ":", ",", "'", "\"", ")", "]", "}", "…", "。", "」", "』", "】", "〉", "》", "›", "»"}};
        return tn::Frontend(std::move(language), options);
    }();
    return frontend;
}

}  // namespace

// Test adapter: model language tags and indexer mapping stay outside the new
// cleanup frontend. The unchanged source below supplies its original vectors.
namespace engine::models::supertonic {
class FrontendSupertonicTokenizer {
public:
    explicit FrontendSupertonicTokenizer(std::shared_ptr<const SupertonicAssets> assets) : assets_(std::move(assets)) {}
    SupertonicTextInputs encode(const std::string & text, const std::string & language) const {
        const auto cleaned = unicode_cleanup_frontend().normalize(text);
        const auto wrapped = "<" + language + ">" + cleaned + "</" + language + ">";
        SupertonicTextInputs result;
        for (const auto cp : decode(wrapped)) result.ids.push_back(assets_->unicode_indexer.at(cp));
        result.length = static_cast<int64_t>(result.ids.size());
        result.mask.assign(result.ids.size(), 1.0F);
        return result;
    }
private:
    std::shared_ptr<const SupertonicAssets> assets_;
};
}  // namespace engine::models::supertonic

namespace engine::text {
std::vector<uint32_t> frontend_nfkd(const std::vector<uint32_t> & codepoints) {
    return decode(unicode_frontend(tn::UnicodeForm::NFKD).normalize(encode(codepoints)));
}
std::vector<uint32_t> frontend_nfd(const std::vector<uint32_t> & codepoints) {
    return decode(unicode_frontend(tn::UnicodeForm::NFD).normalize(encode(codepoints)));
}
bool frontend_append_nfkd(uint32_t cp, std::vector<uint32_t> & out) {
    const auto decomposed = frontend_nfkd({cp});
    if (decomposed == std::vector<uint32_t>{cp}) return false;
    out.insert(out.end(), decomposed.begin(), decomposed.end());
    return true;
}
bool frontend_append_nfd(uint32_t cp, std::vector<uint32_t> & out) {
    const auto decomposed = frontend_nfd({cp});
    if (decomposed == std::vector<uint32_t>{cp}) return false;
    out.insert(out.end(), decomposed.begin(), decomposed.end());
    return true;
}
}  // namespace engine::text

#define append_known_unicode_decomposition frontend_append_nfd
#define decompose_known_unicode_codepoints frontend_nfd
#define append_nfkd_decomposition frontend_append_nfkd
#define normalize_nfkd_codepoints frontend_nfkd
#define SupertonicTextTokenizer FrontendSupertonicTokenizer
#define main legacy_main
#include "test_unicode_normalization.cpp"
#undef main
#undef SupertonicTextTokenizer

int main(int, char **) {
    engine::debug::configure_logging({true, std::nullopt});
    const auto started = std::chrono::steady_clock::now();
    const auto result = legacy_main();
    engine::debug::timing_log_scalar("session.wall_ms", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
    return result;
}
