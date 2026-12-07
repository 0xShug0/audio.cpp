#include "engine/framework/text/moss_tts_normalization.h"
#include "engine/framework/text/normalization/languages.h"
#include "engine/framework/text/normalization/layout.h"
#include "engine/framework/text/normalization/text_rules.h"
#include "engine/framework/debug/trace.h"

#include <algorithm>
#include <chrono>

namespace n = engine::text::normalization;
namespace {
n::Frontend prose_frontend() {
    n::Language language{"zh", {}, {}};
    auto cleanup = n::codepoint_rule("controls", 0, [](uint32_t cp) -> std::optional<std::string> {
        if ((cp >= 0x200b && cp <= 0x200d) || cp == 0xfeff || (cp < 32 && cp != 10 && cp != 9) || (cp >= 0x7f && cp <= 0x9f)) return std::string();
        if (cp == 0x3000) return std::string(" ");
        return std::nullopt;
    });
    cleanup.phase = n::RulePhase::Prepare;
    language.rules.push_back(std::move(cleanup));
    auto cr = n::lexicon_rule("newlines", 1, {{"\r\n", "\n"}, {"\r", "\n"}}, n::WordBoundary::None);
    cr.phase = n::RulePhase::Prepare;
    language.rules.push_back(std::move(cr));
    auto links = n::markdown_link_rule("links", 0);
    links.phase = n::RulePhase::Prepare;
    links.pass = 1;
    language.rules.push_back(std::move(links));
    auto markers = n::regex_rule("line-markers", 0, R"((?:#{1,6}|>|[-*+]|[0-9]+[.)])[ \t]+)",
        [](const std::cmatch &, const n::Context & context) -> std::optional<n::Value> {
            size_t before = context.offset;
            while (before > 0 && (context.text[before - 1] == ' ' || context.text[before - 1] == '\t')) --before;
            if (before != 0 && context.text[before - 1] != '\n') return std::nullopt;
            return n::Expansion{""};
        });
    markers.phase = n::RulePhase::Prepare;
    markers.pass = 2;
    language.rules.push_back(std::move(markers));
    auto lines = n::sentence_lines_rule("lines", 0, {"。", {}}, n::LineTermination::BetweenLines, "");
    lines.phase = n::RulePhase::Prepare;
    lines.pass = 3;
    language.rules.push_back(std::move(lines));
    const auto protect = [&](std::string name, int priority, std::string pattern, n::RegexParser parser) {
        auto rule = n::regex_rule(std::move(name), priority, std::move(pattern), std::move(parser));
        rule.phase = n::RulePhase::ProtectPrepared;
        language.rules.push_back(std::move(rule));
    };
    const auto opaque = [](const std::cmatch & match, const n::Context &) -> std::optional<n::Value> { return n::Protected{match.str()}; };
    protect("url", 30, R"(https?://[!-~]+)", opaque);
    protect("email", 20, R"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})", opaque);
    protect("annotation", 30, R"(\[[^\]\r\n]*\]|\{[^}\r\n]*\})", opaque);
    protect("mention", 10, R"(@[A-Za-z0-9_]{1,32}|#[A-Za-z0-9_]+)", opaque);
    protect("file", 5, R"(\.?[A-Za-z0-9][A-Za-z0-9._/+:-]*[A-Za-z0-9]|\.[A-Za-z0-9])",
        [](const std::cmatch & match, const n::Context &) -> std::optional<n::Value> {
            const auto text = match.str();
            const bool letter = std::any_of(text.begin(), text.end(), [](char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); });
            if (!letter || text.find_first_of("._/+:-") == std::string::npos) return std::nullopt;
            return n::Protected{text};
        });
    language.rules.push_back(n::label_sequence_rule("labels", 10,
        {{"【", "】", "。"}, {"〖", "〗", "。"}, {"『", "』", "。"}, {"「", "」", "。"}, {"《", "》", ""}},
        {"。", "！", "？", "；", "!", "?", ";"}));
    language.rules.push_back(n::regex_rule("arrows-ascii", 0, R"([ \t]*(?:<?[-=]+>|<[-=]+)[ \t]*)",
        [](const std::cmatch &, const n::Context &) -> std::optional<n::Value> { return n::Expansion{"，"}; }));
    language.rules.push_back(n::lexicon_rule("arrows", 0, {{"→", "，"}, {"←", "，"}, {"↔", "，"}, {"⇒", "，"}, {"⇐", "，"}, {"⇔", "，"}}, n::WordBoundary::None));
    language.rules.push_back(n::regex_rule("long-dashes", 0, R"((?:—|–|―|-){2,})",
        [](const std::cmatch &, const n::Context &) -> std::optional<n::Value> { return n::Expansion{"。"}; }));
    auto ellipses = n::regex_rule("ellipses", 10, R"((?:\.|…)+)",
        [](const std::cmatch & match, const n::Context &) -> std::optional<n::Value> {
            const auto text = match.str();
            const auto dots = static_cast<size_t>(std::count(text.begin(), text.end(), '.'));
            if (dots >= 3 || (text.size() - dots) / 3 >= 2) return n::Expansion{"。"};
            return std::nullopt;
        });
    ellipses.phase = n::RulePhase::Format;
    language.rules.push_back(std::move(ellipses));
    const std::vector<std::pair<std::string, std::string>> marks = {
        {"(?:。|．){2,}", "。"}, {"(?:，|,){2,}", "，"}, {"(?:!|！){2,}", "！"}, {"(?:\\?|？){2,}", "？"}
    };
    for (size_t i = 0; i < marks.size(); ++i) {
        auto rule = n::regex_rule("repeated-mark-" + std::to_string(i), 0, marks[i].first,
            [replacement = marks[i].second](const std::cmatch &, const n::Context &) -> std::optional<n::Value> { return n::Expansion{replacement}; });
        rule.phase = n::RulePhase::Format;
        rule.pass = 1;
        language.rules.push_back(std::move(rule));
    }
    using T = n::TokenClass;
    n::Options options;
    options.unicode = n::UnicodeForm::Preserve;
    options.rules = n::RuleSelection::IncludeHeuristics;
    options.spacing = std::make_shared<n::Spacing>(std::vector<n::SpacingRule>{
        {"han-han-number", {T::Han, T::Kana}, {T::Han, T::Kana, T::Number}, ""},
        {"number-han", {T::Number}, {T::Han, T::Kana}, ""},
        {"han-word", {T::Han, T::Kana}, {T::Word}, " "},
        {"word-han", {T::Word}, {T::Han, T::Kana}, " "},
        {"before-punctuation", {T::Any}, {T::Punctuation, T::CjkPunctuation, T::Closing}, ""},
        {"after-opening", {T::Opening, T::CjkPunctuation}, {T::Any}, ""}
    }, U"._/+:-", std::vector<std::pair<std::string, T>>{{"file", T::Word}, {"url", T::Word}, {"email", T::Word}, {"mention", T::Word}});
    return n::Frontend(std::move(language), std::move(options));
}
}
namespace engine::text {
std::string frontend_moss_text(const std::string & input) {
    static const auto frontend = prose_frontend();
    return frontend.normalize(input);
}
}
#define normalize_moss_tts_text frontend_moss_text
#define main original_moss_main
#include "../moss_tts_v15/text_normalization_test.cpp"
#undef main
#undef normalize_moss_tts_text

int main(int argc, char ** argv) {
    engine::debug::configure_logging({true, std::nullopt});
    const auto start = std::chrono::steady_clock::now();
    const int reference = original_moss_main(argc, argv);
    auto regressions = arg_value(argc, argv, "--regressions", "");
    if (regressions.empty()) throw std::invalid_argument("--regressions is required");
    std::string option = "--vectors";
    char * regression_args[] = {argv[0], option.data(), regressions.data()};
    const int regression = original_moss_main(3, regression_args);
    engine::debug::timing_log_scalar("session.wall_ms", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    return reference || regression;
}
