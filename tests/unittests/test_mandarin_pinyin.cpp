#include "mandarin_reference.h"
#include "engine/framework/text/TN/languages.h"
#include "engine/framework/text/pronunciation/mandarin_pinyin.h"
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

int main(int argc, char ** argv) try {
    engine::debug::configure_logging({true, std::nullopt});
    const auto started = std::chrono::steady_clock::now();
    if (argc == 4 && std::string(argv[2]) == "--reference") {
        run_mandarin_reference(argv[3]);
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
        return 0;
    }
    const auto combined = MandarinPinyinReader(engine::io::json::parse(
        R"({"银":"yin2","行":"xing2","银行":"yin2 hang2","你":"ni3","好":"hao3","你好":"ni3 hao3"})").as_object());
    const auto split = MandarinPinyinReader(
        engine::io::json::parse(R"({"银":"yin2","行":"xing2","你":"ni3","好":"hao3"})").as_object(),
        engine::io::json::parse(R"({"银行":["yin2","hang2"],"你好":["ni3","hao3"]})").as_object());
    for (const auto * json_reader : {&combined, &split}) {
        require(json_reader->lazy_pinyin("银行行OK") == std::vector<std::string>{"yin2", "hang2", "xing2", "OK"},
            "Owned JSON dictionary uses phrase and character readings after source destruction");
        require(json_reader->lazy_pinyin(std::vector<std::string>{"银行行"}) ==
            std::vector<std::string>{"yin2", "xing2", "xing2"}, "Honor explicit word boundaries");
        require(json_reader->lazy_pinyin("你好", {engine::text::PinyinStyle::Tone3, true}) ==
            std::vector<std::string>{"ni2", "hao3"}, "Apply tone sandhi to JSON phrase readings");
    }
    rejects([] { MandarinPinyinReader invalid(engine::io::json::parse(R"({"银行":"yin2"})").as_object()); },
        "Combined JSON requires one syllable per character");
    rejects([] { MandarinPinyinReader invalid(engine::io::json::parse(R"({"银行":["yin2",""]})").as_object()); },
        "Empty phrase syllable");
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

    const auto contextual = engine::io::json::parse(R"({"银行":"yin2 hang2","行":"xing2","家":"jia1"})");
    const auto & dict = contextual.as_object();
    const auto predict = [](size_t i) -> std::string { return i == 0 ? "hang2" : ""; };
    require(MandarinPinyinReader::read_word(dict, U"银行", predict) == std::vector<std::string>{"yin2", "hang2"},
        "Whole phrases take priority over contextual readings");
    require(MandarinPinyinReader::read_word(dict, U"行家！", predict) == std::vector<std::string>{"hang2", "jia1", "！"},
        "Resolve polyphones, then dictionary characters, preserving punctuation");
    require(MandarinPinyinReader::read_word(dict, U"行", predict) == std::vector<std::string>{"hang2"},
        "An isolated polyphone uses the contextual reading");
    rejects([&] { MandarinPinyinReader::read_word(phrases, U"坏词", predict); }, "Incomplete contextual phrase");

    const auto root = std::filesystem::temp_directory_path() /
        ("mandarin-pinyin-test-" + std::to_string(started.time_since_epoch().count()));
    std::filesystem::create_directories(root);
    const auto character_path = root / "characters.tsv", phrase_path = root / "phrases.tsv";
    std::ofstream(character_path) << "# codepoints\n94F6\tyin2\r\n884C\txing2\n5BB6\tjia1\n957F\tchang2\n5927\tda4\n8863\tyi1\n0x20000\the1\n4E00\t\n";
    std::ofstream(phrase_path) << "银行\tyin2 hang2\r\n长大\tzhang3 da4\n长大衣\tchang2 da4 yi1\n";
    const MandarinPinyinReader reader(character_path, phrase_path);
    std::ofstream(character_path) << "4F60\tni3\n597D\thao3\n4E0D\tbu4\n662F\tshi4\n4E00\tyi1\n5929\ttian1\n4E24\tliang3\n4E8C\ter4\n767E\tbai3\n5206\tfen1\n4E4B\tzhi1\n5341\tshi2\n70B9\tdian3\n4E94\twu3\n8FD8\thai2\n6709\tyou3\n5C31\tjiu4\n5230\tdao4\n";
    std::ofstream(phrase_path) << "你好\tni3 hao3\n";
    const MandarinPinyinReader mandarin(character_path, phrase_path);
    std::ofstream(character_path) << "516D\tliu6\n";
    const MandarinPinyinReader invalid_tone(character_path, phrase_path);
    rejects([&] { invalid_tone.lazy_pinyin("六"); }, "Invalid numbered tone");
    require(invalid_tone.read_text("六") == std::vector<std::string>{"liu6"}, "Raw dictionary lookup remains literal");
    using namespace engine::text;
    PinyinOptions options;
    options.tone_sandhi = true;
    require(mandarin.lazy_pinyin("你好，ABC 123") == std::vector<std::string>{"ni3", "hao3", "，ABC 123"},
        "Raw text preserves non-Han runs and dictionary tones");
    require(mandarin.lazy_pinyin(std::vector<std::string>{"你好", "不是", "一天"}, options) ==
        std::vector<std::string>{"ni2", "hao3", "bu2", "shi4", "yi4", "tian1"}, "Word-level tone sandhi");
    require(mandarin.lazy_pinyin(std::vector<std::string>{"你", "好"}, options) ==
        std::vector<std::string>{"ni3", "hao3"}, "Sandhi respects word boundaries");
    std::ofstream(root / "dict") << "银行家 100 n\n长大 100 v\n";
    std::ofstream(root / "hmm") << "0 0 0 0\n0 0 0 0\n0 0 0 0\n0 0 0 0\n0 0 0 0\n银:0\n行:0\n家:0\n长:0\n";
    const JiebaSegmenter jieba(root / "dict", root / "hmm");
    const auto copied = [&] {
        std::ofstream(root / "duplicates", std::ios::binary)
            << "长江大桥 1 n\r\n长江 10 n\n大桥 10 n\n长江大桥 100 n";
        const JiebaSegmenter source(root / "duplicates", root / "hmm");
        return JiebaSegmenter(source);
    }();
    std::filesystem::remove(root / "duplicates");
    require(copied.cut("长江大桥") == std::vector<std::string>{"长江大桥"},
        "Copied Jieba owns dictionary data and uses the last duplicate frequency");
    const auto inventory = engine::io::json::parse(
        R"({"zhang3":"ʈʂɑŋ³","da4":"ta⁴","yi1":"i¹","ni3":"ni³","hao3":"xau³"})");
    const auto & ipa = inventory.as_object();
    require(reader.ipa_text("长大衣，AI 𠀀!", jieba, ipa, HanCoverage::UnifiedIdeographs) ==
        "ʈʂɑŋ³ta⁴ i¹，AI 𠀀!", "dictionary IPA respects word boundaries, coverage and literals");
    require(mandarin.ipa_text("你!好", jieba, ipa) == "ni³!xau³", "no word space across punctuation");
    rejects([&] { reader.ipa_text("兙", jieba, ipa); }, "unresolved Han character");
    rejects([&] { reader.ipa_text("银行", jieba, ipa); }, "missing IPA mapping");
    const MandarinPinyinReader::PhoneInventory phones{{"ni", {"n", "i"}}, {"hao", {"h", "ao"}}};
    std::vector<std::pair<std::string, char>> toned;
    mandarin.pronounce("你!好", jieba, phones, [&](const auto & phone, char tone) {
        toned.emplace_back(phone, tone);
    });
    require(toned == std::vector<std::pair<std::string, char>>{
        {"n", 0}, {"i", '3'}, {"!", 0}, {"h", 0}, {"ao", '3'}},
        "separate tones and preserve literal symbols");
    require(mandarin.pinyin_text("你好。", jieba) == "ni3 hao3.", "pinyin spacing and sentence ending");
    namespace tn = engine::text::normalization;
    tn::ChineseOptions chinese_options;
    chinese_options.numerals = tn::ChineseNumerals::Spoken;
    chinese_options.numeric_classes = {tn::NumericClass::Number, tn::NumericClass::Measurement};
    chinese_options.units = {{"%", {"百分之", ""}}};
    const tn::Frontend numerals(tn::chinese(chinese_options));
    auto mixed_rules = tn::chinese(chinese_options);
    mixed_rules.add_rules({{normalization::Regex, 10, "AI", "人工智能"}});
    const normalization::Frontend mixed_frontend(std::move(mixed_rules));
    const auto quantities = mixed_frontend.analyze("AI增长13%和4倍");
    require(quantities.output == "人工智能增长百分之十三和四倍" &&
            quantities.output == mixed_frontend.normalize("AI增长13%和4倍"), "lexical expansion and quantities");
    std::vector<std::string> readings;
    for (const auto & span : quantities.spans)
        if (span.quantity) readings.push_back(span.text);
    require(readings == std::vector<std::string>{"百分之十三", "四"}, "verbalized quantity boundaries");
    const auto spoken = reader.ipa_words(numerals.analyze("长大衣 AI").spans, jieba);
    require(spoken.size() == 3 && spoken[0].form == "长大" && spoken[0].phones.front() == "ʈʂʰ" &&
        spoken[1].form == "衣" && spoken[2].form == "AI" && spoken[2].phones.empty(),
        "phrase lookup spans words and keeps the foreign run intact");
    const auto foreign_words = mandarin.ipa_words(numerals.analyze("你好! AI+audio, world?").spans, jieba);
    require(foreign_words.size() == 5 && foreign_words[1].mark == '!' &&
            foreign_words[2].form == "AI" && foreign_words[3].form == "audio" &&
            foreign_words[3].mark == ',' && foreign_words[4].form == "world" &&
            foreign_words[4].mark == '?', "separate foreign words and retain clause marks");
    require(tn::Frontend(tn::chinese()).normalize("200") == "两百" && numerals.normalize("200") == "二百",
            "standard and spoken numeral readings");
    require(numerals.normalize("温度是-3度，最低−12.5度") == "温度是负三度，最低负十二点五度",
            "retain unary minus after unspaced Chinese text");
    require(numerals.normalize("-20.5%") == "负百分之二十点五", "sign before percent");
    require(numerals.normalize("2024年2月2日 2年级 2个人 02 2,000") ==
        "二零二四年二月二日 二年级 两个人 零二 两千", "calendar, grade, counter, ID and grouping");
    for (const auto & [input, expected] : std::initializer_list<std::pair<const char *, const char *>>{
            {"还有1 2天就到。", "还有一两天就到"}, {"20.5%!", "百分之二十点五"}}) {
        const auto words = mandarin.ipa_words(numerals.analyze(input).spans, jieba);
        std::string spoken;
        for (const auto & word : words) {
            require(!word.phones.empty(), "Mandarin numerals must not reach the English voice");
            spoken += word.form;
        }
        require(spoken == expected, "retain numeric readings");
    }
    const auto percent = mandarin.ipa_words(numerals.analyze("20.5%!").spans, jieba);
    require(percent.size() == 1 && percent.front().mark == '!', "percentage is a single word with clause punctuation");
    const auto greeting = mandarin.ipa_words(numerals.analyze("你好").spans, jieba);
    require(greeting.front().phones[1] == "i˧˥", "third-tone sandhi across a clause");
    const auto negation = mandarin.ipa_words(numerals.analyze("不是").spans, jieba);
    require(negation.front().phones.back() == "u˧˥", "bu before fourth tone");
    const auto repeated = mandarin.ipa_words(numerals.analyze("是不是").spans, jieba);
    require(repeated[1].phones.back() == "u", "neutral bu between repetitions");
    const auto mixed = reader.pronounce("银行家，AI😀", jieba);
    std::vector<std::string> values;
    for (const auto & reading : mixed) values.push_back(reading.value);
    require(values == std::vector<std::string>{"yin2", "hang2", "jia1", "，", "A", "I", "😀"},
        "Find embedded phrases and split non-Han text by Unicode character");
    require(mixed[0].word_start && !mixed[2].word_start && mixed[4].kind == PinyinReading::Kind::Literal, "Jieba boundaries and literals");
    const auto unknown = reader.pronounce("兙5", jieba);
    require(unknown.size() == 2 && unknown[0].kind == PinyinReading::Kind::Unresolved &&
        unknown[1].kind == PinyinReading::Kind::Literal, "Distinguish unknown Han from literal digits");
    const auto adjacent = reader.pronounce("银行家长大", jieba);
    require(adjacent.size() == 5 && adjacent[3].word_start && adjacent[3].value == "zhang3", "Adjacent words");
    const auto check_tones = [](std::u32string_view word, std::vector<std::string> input,
                              const std::vector<std::string> & expected) {
        engine::text::apply_mandarin_tone_sandhi(word, input);
        require(input == expected, "Mandarin surface tones");
    };
    check_tones(U"你好", {"ni3","hao3"}, {"ni2","hao3"});
    check_tones(U"展览馆", {"zhan3","lan3","guan3"}, {"zhan2","lan2","guan3"});
    check_tones(U"好不好", {"hao3","bu4","hao3"}, {"hao3","bu5","hao3"});
    check_tones(U"看不到", {"kan4","bu2","dao4"}, {"kan4","bu5","dao4"});
    check_tones(U"忍不住", {"ren3","bu2","zhu4"}, {"ren3","bu5","zhu4"});
    check_tones(U"舍不得", {"she3","bu4","de2"}, {"she3","bu5","de2"});
    check_tones(U"用不着", {"yong4","bu4","zhao2"}, {"yong4","bu5","zhao2"});
    check_tones(U"听不懂", {"ting1","bu4","dong3"}, {"ting1","bu5","dong3"});
    // Jieba separates 我 from 不去. The full sentence is covered by the model fixture.
    check_tones(U"我", {"wo3"}, {"wo3"});
    check_tones(U"不去", {"bu4","qu4"}, {"bu2","qu4"});
    check_tones(U"搞不定", {"gao3","bu2","ding4"}, {"gao3","bu5","ding4"});
    check_tones(U"拿不准", {"na2","bu4","zhun3"}, {"na2","bu5","zhun3"});
    check_tones(U"第十一年", {"di4","shi2","yi1","nian2"}, {"di4","shi2","yi1","nian2"});
    check_tones(U"十一岁", {"shi2","yi1","sui4"}, {"shi2","yi1","sui4"});
    std::vector<std::string> number{"yi1","bai3","yi4","shi2"};
    apply_mandarin_tone_sandhi(U"一百一十", number, {}, U"百十");
    require(number == std::vector<std::string>{"yi4","bai3","yi1","shi2"}, "Initial and internal numeric 一");
    check_tones(U"不不不", {"bu4","bu4","bu4"}, {"bu4","bu4","bu4"});
    check_tones(U"我说不", {"wo3","shuo1","bu4"}, {"wo3","shuo1","bu4"});
    check_tones(U"十一月", {"shi2","yi1","yue4"}, {"shi2","yi1","yue4"});
    check_tones(U"二十一日", {"er4","shi2","yi1","ri4"}, {"er4","shi2","yi1","ri4"});
    check_tones(U"十一号", {"shi2","yi1","hao4"}, {"shi2","yi1","hao4"});
    check_tones(U"不是", {"bu4","shi4"}, {"bu2","shi4"});
    check_tones(U"一个", {"yi1","ge4"}, {"yi2","ge4"});
    check_tones(U"看一看", {"kan4","yi1","kan4"}, {"kan4","yi5","kan4"});
    check_tones(U"第一名", {"di4","yi1","ming2"}, {"di4","yi1","ming2"});
    check_tones(U"一二三", {"yi1","er4","san1"}, {"yi1","er4","san1"});
    check_tones(U"你，好", {"ni3","，","hao3"}, {"ni3","，","hao3"});
    rejects([] { std::vector<std::string> r{"ni3"}; apply_mandarin_tone_sandhi(U"你好", r); }, "Misaligned sandhi input");
    rejects([] { std::vector<std::string> r{"yi6","ge4"}; apply_mandarin_tone_sandhi(U"一个", r); }, "Invalid tone before sandhi");
    using Match = MandarinToneOverride::Match;
    const std::vector<MandarinToneOverride> overrides = {
        {Match::Prefix, U"一月", 0, 1},
        {Match::Suffix, U"儿", 0, 5, {U"女儿"}},
    };
    std::vector<std::string> calendar{"yi1", "yue4", "fen4"};
    apply_mandarin_tone_sandhi(U"一月份", calendar, overrides);
    require(calendar == std::vector<std::string>{"yi1", "yue4", "fen4"}, "Calendar override after sandhi");
    std::vector<std::string> flower{"hua1", "er2"};
    apply_mandarin_tone_sandhi(U"花儿", flower, overrides);
    require(flower.back() == "er5", "Neutral suffix");
    std::vector<std::string> daughter{"nv3", "er2"};
    apply_mandarin_tone_sandhi(U"女儿", daughter, overrides);
    require(daughter.back() == "er2", "Exact exclusion");
    std::vector<std::string> literal{"花", "儿"};
    apply_mandarin_tone_sandhi(U"花儿", literal, overrides);
    require(literal.back() == "儿", "Keep unresolved suffix");
    apply_mandarin_tone_sandhi(U"花儿", flower, {{Match::Prefix, U"花儿", 1, 2}, {Match::Suffix, U"儿", 0, 5}});
    require(flower.back() == "er5", "Later override wins");
    rejects([&] { apply_mandarin_tone_sandhi(U"花儿", flower, {{Match::Suffix, U"儿", 1, 5}}); }, "Invalid index");
    rejects([&] { apply_mandarin_tone_sandhi(U"花儿", flower, {{Match::Suffix, U"儿", 0, 6}}); }, "Invalid tone");
    const PinyinOptions zhuyin{PinyinStyle::Bopomofo};
    require(format_pinyin("ma1", zhuyin) == "ㄇㄚ" && format_pinyin("ma2", zhuyin) == "ㄇㄚˊ" &&
        format_pinyin("ma3", zhuyin) == "ㄇㄚˇ" && format_pinyin("ma4", zhuyin) == "ㄇㄚˋ" &&
        format_pinyin("ma5", zhuyin) == "ㄇㄚ˙" && format_pinyin("ma0", zhuyin) == "ㄇㄚ˙",
        "Zhuyin tones");
    require(mandarin.lazy_pinyin("你好！", zhuyin) == std::vector<std::string>{"ㄋㄧˇ","ㄏㄠˇ","！"}, "Zhuyin and literals");
    require(format_pinyin("yuè", zhuyin) == "ㄩㄝˋ" && format_pinyin("zhōng", {PinyinStyle::BopomofoFirst}) == "ㄓ",
        "Zhuyin marked input and first symbol");
    rejects([&] { format_pinyin("liu6", zhuyin); }, "Invalid Zhuyin tone");
    rejects([&] { format_pinyin("ma10", zhuyin); }, "Duplicate Zhuyin tone");
    require(format_pinyin("liu4", zhuyin) == "ㄌㄧㄡˋ", "Zhuyin without a model dictionary");
    require(reader.segment("长大衣银行家") == std::vector<std::string>{"长大衣", "银行", "家"}, "MMSEG");
    require(format_pinyin("nǚ") == "nv3" && format_pinyin("lüe4", {PinyinStyle::Tone}) == "lüè",
        "Umlaut conversion and tone placement");
    require(format_pinyin("liu2", {PinyinStyle::FinalsTone3}) == "iou2", "Standard expanded final");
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
