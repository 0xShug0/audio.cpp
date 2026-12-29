#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/json.h"
#include "engine/framework/text/pronunciation/japanese.h"
#include "engine/framework/text/transliteration/japanese_kana.h"
#include "test_assert.h"

#include <chrono>
#include <iostream>

using namespace engine::text;
using engine::test::require;
namespace json = engine::io::json;

// Test-only bridge to the upstream assertions, following mandarin_reference.
static void reference(const std::string & mode, const std::filesystem::path & dictionary) {
    std::unique_ptr<IpadicKanjiReader> ipadic;
    std::unique_ptr<MecabReader> mecab;
    if (mode == "ipadic") ipadic = std::make_unique<IpadicKanjiReader>(dictionary);
    if (mode == "mecab") {
        mecab = MecabReader::try_load(dictionary, MecabReader::Dictionary::Ipadic);
        require(mecab != nullptr, "MeCab not installed");
    }
    std::string line;
    while (std::getline(std::cin, line)) {
        const auto request = json::parse(line);
        const auto & text = request.require("text").as_string();
        if (ipadic || mecab) {
            const bool base = json::optional_bool(request, "base", true);
            const auto tokens = ipadic ? ipadic->analyze(text, base) : mecab->analyze(text, base);
            json::Value::Array output;
            for (const auto & t : tokens) {
                require(text.substr(t.offset, t.surface.size()) == t.surface, "invalid byte offset");
                json::Value::Array fields;
                for (const auto & s : {t.surface, t.part_of_speech, t.inflection_type, t.inflection_form,
                                      t.base_form, t.reading, t.pronunciation})
                    fields.push_back(json::Value::make_string(s));
                fields.push_back(json::Value::make_string(t.unknown ? "UNKNOWN" : t.user_dictionary ? "USER_DICT" : "SYS_DICT"));
                output.push_back(json::Value::make_array(std::move(fields)));
            }
            std::cout << json::stringify(json::Value::make_array(std::move(output))) << std::endl;
        } else {
            const auto & op = request.require("op").as_string();
            KanaOptions options{json::optional_bool(request, "passRomaji", false),
                                json::optional_bool(request, "useObsoleteKana", false),
                                json::optional_bool(request, "convertLongVowelMark", true),
                                json::optional_bool(request, "IMEMode", false)};
            std::string result;
            if (op == "toKana") result = romaji_to_kana(text, options);
            else if (op == "toRomaji") result = kana_to_romaji(text, json::optional_bool(request, "upcaseKatakana", false));
            else if (op == "toHiragana") result = to_hiragana(text, options);
            else if (op == "toKatakana") result = to_katakana(text, options);
            else throw std::invalid_argument("Unexpected operation");
            std::cout << json::stringify(json::Value::make_string(result)) << std::endl;
        }
    }
}

int main(int argc, char ** argv) try {
    engine::debug::configure_logging({true, std::nullopt});
    const auto start = std::chrono::steady_clock::now();
    if (argc == 5 && std::string(argv[2]) == "--reference") {
        reference(argv[3], std::filesystem::u8path(argv[4]));
    } else {
        std::vector<JapaneseToken> words(2);
        words[0].inflection_form = "未然ウ接続";
        words[0].surface = "しょ";
        words[0].pronunciation = "ショ";
        words[1].surface = "う";
        words[1].pronunciation = "*";
        require(japanese_spoken_kana(words) == "しょー", "volitional lengthening");
        require(japanese_ipa_words(words).front().phones == std::vector<std::string>{"ɕ", "oː"}, "spoken long vowel");
        words[0].inflection_form.clear();
        require(japanese_spoken_kana(words) == "しょ う", "literal unknown");
        words[0].surface = "行っ";
        words[1].surface = "た";
        words[0].pronunciation = "イッ";
        words[1].pronunciation = "タ";
        const auto geminate = japanese_ipa_words(words);
        require(geminate[1].phones == std::vector<std::string>{"tː", "a"}, "cross-word gemination");
        std::vector<JapaneseToken> mixed(5);
        mixed[0].surface = "声";
        mixed[0].pronunciation = "コエ";
        mixed[1].surface = "!";
        mixed[2].surface = "hello";
        mixed[3].surface = "★";
        mixed[4].surface = "AI";
        mixed[4].pronunciation = "エーアイ";
        const auto foreign = japanese_ipa_words(mixed);
        require(foreign.size() == 3 && !foreign[0].phones.empty() && foreign[0].mark == '!' &&
                foreign[1].form == "hello" && foreign[1].phones.empty() && !foreign[2].phones.empty(),
                "unresolved Latin words need fallback, retain acronym readings");
        // 価格は20%上がった。 can reach the reader with a separate percent token.
        std::vector<JapaneseToken> price(4);
        price[0].surface = "価格は";
        price[0].pronunciation = "カカクワ";
        price[1].surface = "20";
        price[2].surface = "％";
        price[2].pronunciation = "パーセント";
        price[3].surface = "上がった";
        price[3].pronunciation = "アガッタ";
        const auto spoken = japanese_ipa_words(price);
        require(spoken.size() == 4 && spoken[1].form == "20" && spoken[1].phones.empty() &&
                spoken[2].form == "％" && !spoken[2].phones.empty(), "keep number fallback and dictionary symbol reading");
        std::vector<JapaneseToken> counter(2);
        counter[0].part_of_speech = "名詞,数,*,*";
        counter[1].part_of_speech = "名詞,接尾,助数詞,*";
        counter[1].surface = "時";
        counter[1].pronunciation = "ジ";
        counter[0].surface = "九";
        counter[0].pronunciation = "キュー";
        require(japanese_spoken_kana(counter) == "く じ", "hour counter");
        counter[1].surface = "人";
        counter[1].pronunciation = "ニン";
        require(japanese_spoken_kana(counter) == "きゅー にん", "person counter");
        counter[0].surface = "七";
        counter[0].pronunciation = "ナナ";
        require(japanese_spoken_kana(counter) == "しち にん", "alternative numeral before people");
        counter[1].surface = "日";
        counter[1].pronunciation = "ニチ";
        require(japanese_spoken_kana(counter) == "なのか", "irregular day");
        auto ten = counter.front();
        ten.surface = "十";
        ten.pronunciation = "ジュー";
        require(japanese_spoken_kana({ten, counter.front(), counter.back()}) == "じゅー しち にち",
                "day readings must match the entire numeral");
        counter[1].surface = "頁";
        counter[1].pronunciation = "ページ";
        require(japanese_spoken_kana({ten, counter[1]}) == "じゅっ ぺーじ", "counter lexical class");
        counter[1].surface = "ピース";
        counter[1].pronunciation = "ピース";
        require(japanese_spoken_kana({ten, counter[1]}) == "じゅー ぴーす", "p onset alone cannot select gemination");
        JapaneseToken verb;
        verb.surface = "追う";
        verb.pronunciation = "オウ";
        require(japanese_ipa_words({verb}).front().phones == std::vector<std::string>{"o", "ɯ"},
                "separate vowels are not a long vowel");
        verb.surface = "ます";
        verb.pronunciation = "マス";
        verb.part_of_speech = "助動詞,*,*,*";
        require(japanese_ipa_words({verb}).front().phones.back() == "ɯ̥", "auxiliary devoicing");
        verb.surface = "升";
        verb.part_of_speech = "名詞,一般,*,*";
        require(japanese_ipa_words({verb}).front().phones.back() == "ɯ", "noun retains its vowel");
        JapaneseLexicon lexicon{{"新聞"}, {{U"し", U"ɕi"}, {U"ぶ", U"bɯ"}, {U"しょ", U"ɕo"}}};
        require(japanese_ipa_text({{"新", U"しん", 0, 6, false}, {"聞", U"ぶん", 3, 6, false}}, lexicon)
                == "ɕimbɯɴ", "lexical grouping before nasal assimilation");
        require(japanese_ipa_text({{"書", U"しょっ", 0, 6, false}}, lexicon) == "ɕoʔ", "lexical digraph and glottal stop");
        require(japanese_ipa_text({{"新", U"しん", 0, 6, false}}, lexicon) == "ɕiɴ", "word-final nasal");
        require(to_hiragana("スーパー") == "すうぱあ", "long vowels");
        require(to_katakana("がっこう") == "ガッコウ", "katakana");
        require(romaji_to_kana("onaji BUTTSUUJI") == "おなじ ブッツウジ", "case by mora");
        require(kana_to_romaji("しんよう・がっこう コーヒー") == "shin'you/gakkou koohii", "romanization");
        require(kana_to_romaji("東京のカフェ🎵") == "東京nokafye🎵", "mixed text");
        auto token = JapaneseToken::from_ipadic("は", 3, "助詞,係助詞,*,*,*,*,は,ハ,ワ", false, false, true);
        require(token.reading == "ハ" && token.pronunciation == "ワ", "reading and pronunciation");
    }
    engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(start));
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
