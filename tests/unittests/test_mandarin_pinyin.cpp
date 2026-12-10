#include "engine/framework/text/mandarin_pinyin_reader.h"
#include "engine/framework/debug/profiler.h"
#include "test_assert.h"

#include <future>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace engine::text;
using engine::test::require;
using engine::test::require_eq;

template<class F>
void rejects(F operation, const std::string & label) {
    bool rejected = false;
    try { operation(); }
    catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, label);
}

std::string numbered(const std::vector<MandarinPinyinReading> & readings) {
    std::string result;
    for (const auto & reading : readings) {
        require(reading.kind != MandarinPinyinReadingKind::UnresolvedHan, "Unexpected unresolved Han character");
        result += reading.syllable ? reading.syllable->numbered() : reading.text;
    }
    return result;
}

MandarinPinyinReader dictionary() {
    return MandarinPinyinReader({
        {"清", {"qing1"}}, {"晨", {"chen2"}}, {"你", {"ni3"}}, {"好", {"hao3"}},
        {"什", {"shen2"}}, {"么", {"me5"}}, {"什么", {"shen2", "me5"}},
        {"银", {"yin2"}}, {"行", {"xing2"}}, {"家", {"jia1"}}, {"银行", {"yin2", "hang2"}},
        {"重", {"zhong4"}}, {"庆", {"qing4"}}, {"重庆", {"chong2", "qing4"}},
        {"长", {"chang2"}}, {"大", {"da4"}}, {"衣", {"yi1"}},
        {"长大", {"zhang3", "da4"}}, {"长大衣", {"chang2", "da4", "yi1"}},
        {"女", {"nǚ"}}, {"绿", {"lǜ"}}, {"〇", {"ling2"}}, {"𠀀", {"he1"}},
    });
}

}  // namespace

int main(int argc, char ** argv) try {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--log") engine::debug::configure_logging({true, std::nullopt});
    }
    const auto started = std::chrono::steady_clock::now();
    const std::vector<std::pair<std::string, std::string>> spellings = {
        {"qing1", "qing1"}, {"QĪNG", "qing1"}, {"qīng1", "qing1"}, {"qíng", "qing2"},
        {"qǐng", "qing3"}, {"qìng", "qing4"}, {"me", "me5"}, {"me0", "me5"}, {"me5", "me5"},
        {"nǚ", "nv3"}, {"nu:3", "nv3"}, {"nü3", "nv3"}, {"NV3", "nv3"},
        {"lǜ", "lv4"}, {"lu:4", "lv4"}, {"ＬǛ４", "lv4"},
        {"jué", "jue2"},
        {"e\xcc\x82\xcc\x8c", "ê3"}, {"ḿ", "m2"}, {"ň", "n3"},
        {"u\xcc\x88\xcc\x80", "v4"},
    };
    for (const auto & item : spellings) {
        require_eq(MandarinPinyinSyllable(item.first).numbered(), item.second, "Canonical pinyin: " + item.first);
    }
    for (const std::string value : {"", "3", "ni6", "ni33", "ni3hao3", "ni 3", "nǐ2", "nǐ\xcc\x81", "!", "你", "n\xcc\x88"}) {
        rejects([&] { MandarinPinyinSyllable parsed(value); }, "Reject malformed syllable: " + value);
    }
    auto reader = dictionary();
    require_eq(numbered(reader.resolve_readings("清晨")), std::string("qing1chen2"), "XTTS-style joined syllables");
    require_eq(numbered(reader.resolve_readings("你好什么")), std::string("ni3hao3shen2me5"), "Lexical tones, neutral tone five, no implicit sandhi");
    require_eq(numbered(reader.resolve_readings("重庆")), std::string("chong2qing4"), "Phrase disambiguates character reading");
    require_eq(numbered(reader.resolve_readings("重")), std::string("zhong4"), "Single-character default");
    require_eq(numbered(reader.resolve_readings("长大衣")), std::string("chang2da4yi1"), "Longest phrase wins");
    require_eq(numbered(reader.resolve_readings("银行家")), std::string("yin2hang2jia1"), "Longest matching phrase prefix");
    require_eq(numbered(reader.resolve_readings("银行家", MandarinPinyinMatch::WholeWord)),
        std::string("yin2xing2jia1"), "Unknown caller-segmented word uses characters, not a different phrase boundary");
    require_eq(numbered(reader.resolve_readings("银行", MandarinPinyinMatch::WholeWord)),
        std::string("yin2hang2"), "Exact caller-segmented word");
    const auto * bank = reader.lookup("银行");
    require(bank && bank->size() == 2 && bank->back().numbered() == "hang2", "Exact dictionary access for caller predictors");
    require(reader.lookup("银行家") == nullptr, "Exact lookup does not invent a phrase reading");
    require(reader.lookup("") == nullptr, "Empty exact lookup");
    require_eq(numbered(reader.resolve_readings("女绿〇𠀀")), std::string("nv3lv4ling2he1"), "Umlaut, ideographic zero and supplementary Han");
    require(reader.resolve_readings("").empty(), "Empty text produces no readings");
    const std::string mixed = "AI 你\t好，42% 😊\nni3 hao3";
    const auto readings = reader.resolve_readings(mixed);
    std::string original;
    size_t offset = 0;
    for (const auto & reading : readings) {
        require_eq(reading.byte_offset, offset, "UTF-8 byte offset");
        original += reading.text;
        offset += reading.text.size();
    }
    require_eq(original, mixed, "Source text preserved byte-for-byte");
    require_eq(numbered(readings), std::string("AI ni3\thao3，42% 😊\nni3 hao3"), "Literal text is not normalized");
    const auto unknown = reader.resolve_readings("龘a");
    require(unknown[0].kind == MandarinPinyinReadingKind::UnresolvedHan && !unknown[0].syllable && unknown[0].text == "龘",
        "Missing Han reading is explicit, not dropped or romanized by guessing");
    require(unknown[1].kind == MandarinPinyinReadingKind::Literal, "Latin remains literal");
    auto tsv = MandarinPinyinReader::from_tsv("# pronunciation data\r\n\n清\tqīng\r\n晨\tchen2\r\n清晨\tqing1 chen2\r\n");
    require_eq(numbered(tsv.resolve_readings("清晨!")), std::string("qing1chen2!"), "Neutral TSV dictionary loading");
    rejects([] { MandarinPinyinReader value(std::vector<MandarinPinyinDictionaryEntry>{}); }, "Empty dictionary is an error");
    rejects([] { MandarinPinyinReader value({{"你好", {"ni3"}}}); }, "One syllable per source character");
    rejects([] { MandarinPinyinReader value({{"你", {"ni3"}}, {"你", {"ni2"}}}); }, "Duplicate entries are not order-dependent overrides");
    rejects([] { MandarinPinyinReader::from_tsv("你 ni3"); }, "Missing TSV field separator");
    rejects([] { MandarinPinyinReader::from_tsv("你\tni3\textra"); }, "Unexpected TSV columns");
    rejects([] { MandarinPinyinReader::from_tsv("你\tni9"); }, "Malformed dictionary pronunciation");
    rejects([&] { reader.resolve_readings(std::string("\xe4\xbd", 2)); }, "Truncated UTF-8");
    rejects([&] { reader.resolve_readings(std::string("\xc0\xaf", 2)); }, "Overlong UTF-8");
    rejects([&] { reader.lookup(std::string("\xed\xa0\x80", 3)); }, "UTF-8 surrogate");

    // Copies retain immutable dictionary ownership; queries keep no request state.
    const auto copy = reader;
    for (const std::string text : {"清晨", "银行家", "清晨"}) {
        require_eq(numbered(copy.resolve_readings(text)), numbered(reader.resolve_readings(text)), "Reader reuse");
    }
    std::vector<std::future<std::string>> queries;
    for (size_t i = 0; i < 4; ++i) {
        queries.push_back(std::async(std::launch::async, [copy] { return numbered(copy.resolve_readings("重庆银行")); }));
    }
    for (auto & query : queries) require_eq(query.get(), std::string("chong2qing4yin2hang2"), "Concurrent immutable lookup");

    engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
    std::cout << "mandarin_pinyin_test passed\n";
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
