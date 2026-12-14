#include "engine/framework/text/transliteration/mandarin_pinyin.h"
#include "engine/framework/debug/profiler.h"
#include "test_assert.h"

#include <fstream>
#include <future>
#include <iostream>
#include <sstream>

namespace {
using engine::text::MandarinPinyinReader;
using engine::test::require;

template<class F>
void rejects(F operation, const std::string & label) {
    bool failed = false;
    try { operation(); }
    catch (const std::exception &) { failed = true; }
    require(failed, label);
}
}  // namespace

int main() try {
    engine::debug::configure_logging({true, std::nullopt});
    const auto started = std::chrono::steady_clock::now();
    const auto dictionary = engine::io::json::parse(R"({
        "characters":{"银":"yin2","行":"xing2","家":"jia1","女":"nǚ","𠀀":"he1"},
        "phrases":{"银行":["yin2","hang2"],"坏词":["huai4"]},
        "words":{"银行":"yin2 hang2","女":"nǚ","空":"","坏":42,"吗":"ma0","空白":"yin2\u000bhang2"}
    })");
    const auto & words = dictionary.require("words").as_object();
    const auto & phrases = dictionary.require("phrases").as_object();
    const auto & characters = dictionary.require("characters").as_object();
    require(MandarinPinyinReader::lookup_word(words, "银行") == std::vector<std::string>{"yin2", "hang2"}, "String-valued exact lookup");
    require(MandarinPinyinReader::lookup_word(words, "空白") == std::vector<std::string>{"yin2", "hang2"}, "ASCII whitespace follows stream tokenization");
    require(MandarinPinyinReader::lookup_word(phrases, "银行") == std::vector<std::string>{"yin2", "hang2"}, "Array-valued exact lookup");
    require(MandarinPinyinReader::lookup_word(words, "银行家").empty(), "Exact lookup does not consume a prefix");
    require(MandarinPinyinReader::lookup_word(words, "女") == std::vector<std::string>{"nǚ"}, "Dictionary spelling is preserved");
    require(MandarinPinyinReader::lookup_word(words, "吗") == std::vector<std::string>{"ma0"}, "Tone zero is not rewritten");
    require(MandarinPinyinReader::read_word(phrases, characters, "银行") == std::vector<std::string>{"yin2", "hang2"}, "Exact phrase takes precedence");
    require(MandarinPinyinReader::read_word(phrases, characters, "银行家") == std::vector<std::string>{"yin2", "xing2", "jia1"}, "Unmatched word uses characters, not a phrase prefix");
    require(MandarinPinyinReader::read_word(phrases, characters, "女𠀀") == std::vector<std::string>{"nǚ", "he1"}, "Supplementary UTF-8 character fallback");
    require(MandarinPinyinReader::read_word(phrases, characters, "").empty(), "Empty word");
    rejects([&] { MandarinPinyinReader::lookup_word(words, "空"); }, "Empty pronunciation fails explicitly");
    rejects([&] { MandarinPinyinReader::lookup_word(words, "坏"); }, "Wrong JSON type fails on access, not unrelated lookup");
    rejects([&] { MandarinPinyinReader::read_word(phrases, characters, "龘"); }, "Missing character fails explicitly");
    rejects([&] { MandarinPinyinReader::read_word(phrases, characters, "坏词"); }, "Short phrase reading cannot silently drop a character");
    for (const std::string invalid : {std::string("\xe4\xbd", 2), std::string("\xc0\xaf", 2), std::string("\xed\xa0\x80", 3)})
        rejects([&] { MandarinPinyinReader::read_word(phrases, characters, invalid); }, "Malformed UTF-8 word");

    const auto root = std::filesystem::temp_directory_path() /
        ("mandarin-pinyin-test-" + std::to_string(started.time_since_epoch().count()));
    std::filesystem::create_directories(root);
    const auto character_path = root / "characters.tsv", phrase_path = root / "phrases.tsv";
    std::ofstream(character_path) << "# codepoints\n94F6\tyin2\r\n884C\txing2\n5BB6\tjia1\n957F\tchang2\n5927\tda4\n8863\tyi1\n0x20000\the1\n4E00\t\n";
    std::ofstream(phrase_path) << "银行\tyin2 hang2\r\n长大\tzhang3 da4\n长大衣\tchang2 da4 yi1\n";
    const MandarinPinyinReader reader(character_path, phrase_path);
    for (const std::string invalid : {"missing separator\n", "4E00oops\tyi1\n", "110000\tyi1\n", "D800\tyi1\n", "FFFFFFFFF\tyi1\n"}) {
        std::ofstream(character_path) << invalid;
        rejects([&] { MandarinPinyinReader malformed(character_path, phrase_path); }, "Malformed codepoint data fails explicitly");
    }
    std::filesystem::remove_all(root);
    require(reader.read_text("银行家") == std::vector<std::string>{"yin2", "hang2", "jia1"}, "Longest phrase followed by character lookup");
    require(reader.read_text("长大衣") == std::vector<std::string>{"chang2", "da4", "yi1"}, "Longest of overlapping phrases wins");
    require(reader.read_text("A 银行，𠀀龘\t") == std::vector<std::string>{"A", " ", "yin2", "hang2", "，", "he1", "龘", "\t"}, "Literal bytes and unknown characters survive");
    require(reader.read_text("").empty(), "Empty text");
    rejects([&] { reader.read_text("一"); }, "Empty matched character pronunciation fails explicitly");
    rejects([&] { reader.read_text(std::string("\xe4\xbd", 2)); }, "Malformed UTF-8 text");
    rejects([&] { MandarinPinyinReader missing(character_path, phrase_path); }, "Missing dictionary is an error");
    require(reader.read_text("银行家") == std::vector<std::string>{"yin2", "hang2", "jia1"}, "Earlier lookups do not change the result");
    std::vector<std::future<std::vector<std::string>>> queries;
    for (int i = 0; i < 4; ++i)
        queries.push_back(std::async(std::launch::async, [&] { return reader.read_text("长大衣银行家"); }));
    for (auto & query : queries)
        require(query.get() == std::vector<std::string>{"chang2", "da4", "yi1", "yin2", "hang2", "jia1"}, "Concurrent immutable reads");
    engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
    std::cout << "mandarin_pinyin_test passed\n";
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
