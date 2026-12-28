#include "engine/framework/text/espeak_phonemizer.h"
#include "test_assert.h"
#include "engine/framework/text/pronunciation/phoneme_alignment.h"
#include <future>
#include <iostream>

int main(int argc, char ** argv) try {
    using engine::audio::EspeakPhonemizer;
    using engine::audio::EspeakOptions;
    using engine::audio::EspeakIpa;
    using engine::audio::EspeakSpacing;
    using engine::test::require;
    require(argc == 3, "expected complete and incomplete test libraries");
    require(engine::audio::syllabic_to_schwa(u8"n\u0329 \u0279\u0329 \u014b\u0329") ==
        u8"\u1d4an \u1d4a\u0279 \u1d4a\u014b", "schwa precedes the whole IPA consonant");
    require(engine::audio::syllabic_to_schwa(u8"\u0329a\u2003\u0329b") == u8"a\u2003b",
        "drop unattached syllabic marks");
    const auto fails = [](auto action) {
        try { action(); } catch (const std::exception &) { return true; }
        return false;
    };
    require(fails([] { EspeakPhonemizer p("/nonexistent/espeak-library", {}, {"en-us"}); }), "missing library");
    require(fails([&] { EspeakPhonemizer p(argv[1], "/nonexistent/espeak-ng-data", {"en-us"}); }), "missing data");
    require(fails([&] { EspeakPhonemizer p(argv[2], {}, {"en-us"}); }), "missing symbol");
    require(fails([&] { EspeakPhonemizer p(argv[1], {}, {}); }), "empty candidates");
    require(fails([&] { EspeakPhonemizer p(argv[1], {}, {""}); }), "empty voice");
    EspeakPhonemizer english(argv[1], {}, {"missing", "en-us"});
    EspeakPhonemizer french(argv[1], {}, {"fr"});
    const std::vector<std::string> stream{"x", "a", "y", "b"};
    const std::vector<std::vector<std::string>> words{{"a"}, {"b"}};
    const auto timing = engine::text::align_word_phonemes(stream, words);
    require(timing.edits == 2 && timing.ranges == std::vector<std::pair<int64_t, int64_t>>{{1, 1}, {3, 3}},
            "keep gaps for timestamps");
    const auto fields = engine::text::split_speech_words("don't 12:30, 3.14!");
    require(fields.size() == 4 && fields[1].numeric_field && fields[2].numeric_field && fields[2].mark == ',' &&
        fields.back().form == "3.14" && fields.back().mark == '!', "clock, apostrophe and decimal boundaries");
    const auto clauses = english.phonemize_words(engine::text::split_speech_words("hello, world!"), 20);
    require(clauses.size() == 2 && clauses[0].mark == ',' && clauses[1].mark == '!', "clause punctuation");
    const auto foreign = english.phonemize_words({{"声", '!', {"a"}}, {"hello"}, {"world"}}, 20,
        engine::audio::EspeakWordMode::Individual);
    require(foreign.size() == 3 && foreign.front().mark == '!' &&
        foreign.front().phones == std::vector<std::string>{"a"} &&
        foreign[1].phones == clauses[0].phones && foreign[2].phones == clauses[1].phones,
        "preserve dictionary phones and pronounce foreign words independently");
    const auto mixed = english.phonemize_words({{"hello"}, {"声", 0, {"a"}}, {"world"}}, 20);
    require(mixed.size() == 3 && mixed[0].phones == clauses[0].phones &&
            mixed[1].phones == foreign[0].phones && mixed[2].phones == clauses[1].phones,
            "resolved words separate contextual clauses");
    require(english.phonemize_words({{"hello"}, {"world"}}, 20).size() == 2, "one group per source word");
    require(english.phonemize_words({{"one hundred"}}, 20).size() == 1, "keep an expanded number together");
    require(fails([&] { english.phonemize_words({{"hello"}, {"world"}}, 1); }), "reject an oversized clause");
    require(english.phonemize("", 2).empty(), "empty text");
    require(english.phonemize("hello|world", 7, "/") == "en-us:7:hello/en-us:7:world", "clauses and mode");
    const EspeakOptions plain{",!?"};
    // Both the no-break space and 你 end in byte 0xA0. Never split them before a mark.
    require(french.phonemize(u8"Bonjour\u00a0! Pouvez-vous confirmer votre arrivée demain\u00a0?", plain) ==
        u8"fr:24322:Bonjour\u00a0! fr:24322:Pouvez-vous confirmer votre arrivée demain\u00a0?",
        "preserve French nonbreaking spaces before punctuation");
    require(english.phonemize(u8"I was thinking about you on my way home, and I miss you 你!", plain) ==
        u8"en-us:24322:I was thinking about you on my way home, en-us:24322:and I miss you 你!",
        "preserve whole UTF-8 characters before punctuation");
    require(english.phonemize("", plain).empty(), "empty IPA");
    require(english.phonemize("?!  ", plain) == "?!", "punctuation only");
    require(english.phonemize("!Hi,  there?!", plain) == "!en-us:24322:Hi,  en-us:24322:there?!",
        "restore leading, inner and trailing punctuation");
    require(english.phonemize("a__b_  (fr)c|d", plain) == "en-us:24322:ab c en-us:24322:d",
        "phone separators, language flags and clause boundaries");
    EspeakOptions separated{u8",!…"};
    separated.phone_separator = "|";
    separated.word_separator = "|_|";
    separated.keep_stress = false;
    require(english.phonemize(u8"ˈa__b_  (fr)ˌc , … d!", separated) ==
        u8"en-us:24322:a|b|_|c|,|…|en-us:24322:d|!", "unstressed IPA with phone and word boundaries");
    require(english.phonemize("a(fr)b", {"!", EspeakIpa::Plain, false}) == "en-us:24322:a(fr)b",
        "preserve language flags");
    require(english.phonemize("a-b", {"-", EspeakIpa::Tied}) == "en-us:221570:a-en-us:221570:b",
        "tied IPA mode");
    const EspeakOptions unicode{u8"\u00bf\u2026!", EspeakIpa::Tied, false, U'^', EspeakSpacing::SeparateFollowing, u8"\u00bf"};
    require(english.phonemize(u8"\u00bfHi\u2026there!", unicode) ==
        u8"\u00bfen-us:24194:Hi\u2026 en-us:24194:there!", "Unicode punctuation and custom tie");
    require(english.phonemize(u8"a\u2014b", unicode) == u8"en-us:24194:a\u2014b",
        "different punctuation with a shared UTF-8 prefix stays in one clause");
    const EspeakOptions initial{u8"¿¡()", EspeakIpa::Plain, true, U'\u0361',
        EspeakSpacing::SeparateFollowing, u8"¿¡"};
    require(english.phonemize(u8"¿¡Hi", initial) == u8"¿¡ en-us:24322:Hi",
        "only a single opening mark attaches to the first word");
    require(english.phonemize("(abc)", initial) == "( en-us:24322:abc)",
        "source parentheses survive language switch removal");
    require(fails([&] { english.phonemize("hello", {"\xc2"}); }), "invalid UTF-8 punctuation");
    require(fails([&] { EspeakPhonemizer p(argv[1], {}, {"missing"}); }), "missing voice");
    require(english.phonemize("hello", 2) == "en-us:2:hello", "reselect after missing voice");
    require(french.phonemize("hello", 2) == "fr:2:hello", "switch voice");
    require(french.phonemize("hello", 2) == "fr:2:hello", "keep voice");
    require(english.phonemize("hello", 2) == "en-us:2:hello", "switch voice back");
    require(fails([&] { english.phonemize("stuck", 2); }), "cursor guard");
    require(fails([&] { EspeakPhonemizer p(argv[2], {}, {"en-us"}); }), "failed library switch");
    require(english.phonemize("hello", 2) == "en-us:2:hello", "recovery after failed switch");
    {
        EspeakPhonemizer temporary(argv[1], {}, {"de"});
        require(temporary.phonemize("hello", 2) == "de:2:hello", "temporary client");
    }
    auto run = [](const EspeakPhonemizer & p, const std::string & expected) {
        for (int i = 0; i < 500; ++i) require(p.phonemize("hello", 2) == expected, "voice isolation");
    };
    auto first = std::async(std::launch::async, [&] { run(english, "en-us:2:hello"); });
    auto second = std::async(std::launch::async, [&] { run(french, "fr:2:hello"); });
    first.get(); second.get();
    std::cout << "Shared eSpeak tests passed (1000 concurrent calls)\n";
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
