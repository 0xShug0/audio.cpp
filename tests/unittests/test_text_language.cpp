#include "engine/framework/text/language.h"
#include "engine/framework/runtime/language.h"
#include "engine/framework/debug/profiler.h"
#include "test_assert.h"

#include <chrono>
#include <iostream>
#include <stdexcept>

int main() try {
    using namespace engine::text;
    using engine::test::require_eq;
    engine::debug::configure_logging({true, std::nullopt});
    const auto start = std::chrono::steady_clock::now();
    const auto rejects = [](auto operation, const char * label) {
        try { operation(); }
        catch (const std::invalid_argument &) { return; }
        throw std::runtime_error(label);
    };

    require_eq(resolve_language(" English\t"), "en", "name");
    require_eq(resolve_language("eng"), "en", "ISO 639-3");
    require_eq(resolve_language("jApAnEse"), "ja", "name casing");
    require_eq(resolve_language("en_us"), "en-US", "region");
    require_eq(resolve_language("zho_hANT_tw"), "zh-Hant-TW", "script and region");
    require_eq(resolve_language("es-419"), "es-419", "numeric region");
    require_eq(resolve_language("iw"), "he", "legacy Hebrew code");
    require_eq(resolve_language("en-GB", LanguageFormat::Name), "English", "base name");
    require_eq(resolve_language("nl", LanguageFormat::ISO3), "nld", "three-letter code");
    require_eq(resolve_language("ger", LanguageFormat::ISO2), "de", "bibliographic code");
    require_eq(resolve_language("Mandarin"), "cmn", "Mandarin");
    require_eq(resolve_language("Cantonese"), "yue", "Cantonese");
    rejects([] { resolve_language("yue", LanguageFormat::ISO2); }, "Cantonese merged with Chinese");
    for (const auto * input : {"", " ", "auto", "unknown", "en-", "en--US", "fr-12", "en-US-GB",
                               "zh-TW-Hant", "en-GB-extra", "en-US-Latn", "English-US"}) {
        rejects([&] { resolve_language(input); }, "invalid tag accepted");
    }

    using namespace engine;
    runtime::TaskRequest request;
    request.text_input = runtime::Transcript{"abc", "ja"};
    request.voice.emplace().style.emplace().language = "fr";
    request.options = {{"language", "ko"}};
    require_eq(*runtime::request_language(request.text_input, request.voice, request.options), "ja", "text first");
    require_eq(*runtime::option_or_text_language(request.options, request.text_input), "ko", "option first");
    request.text_input->language.clear();
    require_eq(*runtime::script_language(request), "fr", "style before options");
    request.voice->style->language = "";
    require_eq(*runtime::script_language(request), "", "empty style clears hint for script conversion");
    require_eq(*runtime::request_language(request.text_input, request.voice, request.options), "ko", "empty style ignored");
    request.voice.reset();
    request.options = {{"lang", "yue"}};
    require_eq(*runtime::script_language(request), "yue", "legacy option");
    request.options.emplace("language", "zh");
    bool conflict = false;
    try { (void)runtime::script_language(request); }
    catch (const std::runtime_error &) { conflict = true; }
    test::require(conflict, "conflicting request aliases");
    LanguageInventory checkpoint;
    checkpoint.add("zh-cn", "chinese");
    require_eq(*checkpoint.find("chinese", "Chinese"), "zh-cn", "checkpoint name");
    test::require(!checkpoint.find("zh-cn", "ZH-CN"), "checkpoint ids must match case");
    checkpoint.add("other", "zh-cn");
    require_eq(*checkpoint.find("zh-cn"), "other", "name-only lookup for Libra");
    require_eq(*checkpoint.find("zh-cn", "zh-cn"), "zh-cn", "exact id wins for OmniVoice");
    require_eq(language_index({"en", "zh-cn"}, "zh-cn"), 1, "ordered id");
    require_eq(language_index({"en", "zh-cn"}, "zh"), -1, "no implicit base id");

    const auto exact = LanguageMap::exact({"en", {"zh", "Mandarin"}}, LanguageFormat::Name);
    require_eq(exact.resolve("en"), "English", "name by code");
    require_eq(exact.resolve("zh"), "Mandarin", "checkpoint label");
    for (const auto * hint : {"EN", " en", "english", "eng", "en-US", "zh_CN", "auto"})
        engine::test::require(!exact.find(hint), "fixed inventory must not accept extra spellings");

    const LanguageMap supported = {"en", "zh", "ja"};
    require_eq(supported.resolve("Japanese"), "ja", "supported name");
    require_eq(supported.resolve("chi"), "zh", "supported language alias");
    for (const auto * input : {"en-GB", "Korean", "cmn", "auto", "none", ""})
        rejects([&] { supported.resolve(input); }, "unsupported language accepted");

    const LanguageMap voices = {{"en-US", "a", {"en", "us", "american english"}},
                                {"en-GB", "b", {"uk", "British English"}}, {"ja", "j"}};
    engine::test::require(voices.equivalent("en", "American English"), "same dialect");
    engine::test::require(!voices.equivalent("en", "uk"), "distinct dialects");
    engine::test::require(voices.equivalent("xyz", "xyz"), "identical unknown codes");
    engine::test::require(!voices.equivalent("xyz", "XYZ"), "unknown codes are literal");
    engine::test::require(!voices.equivalent("en", "a"), "opaque output is not an alias");
    require_eq(voices.resolve("EN"), "a", "explicit default dialect");
    require_eq(voices.resolve("English"), "a", "alias via standard name");
    require_eq(voices.resolve("british english"), "b", "voice label");
    require_eq(voices.resolve("ENG_GB"), "b", "regional alias");
    require_eq(voices.resolve("ja"), "j", "model code");
    rejects([&] { voices.resolve("en-AU"); }, "undeclared region accepted");
    rejects([] { LanguageMap map = {{"en-GB", "b", {"us"}}, {"en-US", "a", {"US"}}}; },
            "ambiguous custom alias accepted");
    rejects([] { LanguageMap map = {{"pt_BR", "p"}, {"pt-br", "q"}}; }, "conflicting tag accepted");

    rejects([] { LanguageMap map = {"en", {"fr", "f", {"English"}}}; }, "conflicting name accepted");
    rejects([] { LanguageMap map = {"en-US", {"fr", "f", {"eng_US"}}}; }, "conflicting locale accepted");
    const LanguageMap speech = {{"zh", "Chinese", {"中文"}}, {"yue", "Cantonese", {"廣東話"}}};
    require_eq(speech.resolve(" 廣東話 "), "Cantonese", "model-specific native name");
    require_eq(speech.resolve("中文"), "Chinese", "model-specific Chinese alias");

    engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(start));
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
