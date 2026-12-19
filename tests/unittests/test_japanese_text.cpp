#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/json.h"
#include "engine/framework/text/pronunciation/mecab_reader.h"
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
