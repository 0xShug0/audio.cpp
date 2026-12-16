#include "engine/community_models/zipvoice/emilia_tokenizer.h"
#include "engine/framework/model_spec/package.h"
#include "engine/framework/text/codepoints.h"
#include "../unittests/test_assert.h"
#include "engine/framework/text/pronunciation/jieba_segmenter.h"

#include <fstream>
#include <iostream>
#include <stdexcept>

int main(int argc, char ** argv) {
    try {
        engine::test::require(argc == 3 && std::string(argv[2]) == "--log",
            "usage: zipvoice_codepoints_test MODEL_GGUF --log");
        auto resources = engine::model_spec::load_resource_bundle_for_family(argv[1], "zipvoice");
        using namespace engine::models::zipvoice;
        const EmiliaTokenizer::TablePaths tables{
            resources.require_file("zh_chars"), resources.require_file("zh_phrases"),
            resources.require_file("zh_syllables"), resources.require_file("zh_jieba_dict"),
            resources.require_file("zh_hmm_model")};
        std::unordered_map<std::string, int32_t> vocab;
        std::ifstream in(resources.require_file("tokens"));
        engine::test::require(static_cast<bool>(in), "tokens file must open");
        std::string line;
        while (std::getline(in, line)) {
            const auto tab = line.find('\t');
            if (tab != std::string::npos) vocab.emplace(line.substr(0, tab), std::stoi(line.substr(tab + 1)));
        }
        EmiliaTokenizer tokenizer(tables, vocab, {});
        // en-us, piper_phonemize 1.5.9, flattened as in ZipVoice.tokenize_EN.
        for (const auto & [input, ipa] : std::vector<std::pair<std::string, std::string>>{
                {"Hello, world!", "həlˈoʊ, wˈɜːld!"},
                {"Hello... world", "həlˈoʊwˈɜːld"},
                {"When the train arrived... everyone on the platform began to cheer.",
                 "wˌɛn ðə tɹˈeɪn ɚɹˈaɪvdˈɛvɹɪwˌʌn ɔnðə plˈætfɔːɹm bɪɡˈæn tə tʃˈɪɹ."},
                {"Hello! World.", "həlˈoʊ!wˈɜːld."},
                {"Hello world! ", "həlˈoʊ wˈɜːld!"},
                {"Hi,there", "hˈaɪ ðˈɛɹ"},
                {"Hi?!", "hˈaɪ?"}}) {
            std::vector<int32_t> expected;
            for (const auto & phone : engine::text::split_codepoints(ipa)) expected.push_back(vocab.at(phone));
            engine::test::require(tokenizer.encode(input) == expected, "ZipVoice clause mismatch for " + input);
        }
        engine::text::JiebaSegmenter segmenter(tables.jieba_dict, tables.hmm_model);
        engine::test::require(segmenter.contains_word("长江") && segmenter.contains_word("大桥") &&
            segmenter.contains_word("长江大桥"), "Jieba must recognize overlapping dictionary entries");
        engine::test::require(!segmenter.contains_word("南京市长江大桥") && !segmenter.contains_word(""),
            "Jieba lookup must reject concatenated words and empty input");
        const std::vector<std::string> cases = {
            "今天我们一起去公园散步，然后回家吃饭。",
            "中华人民共和国 南京市长江大桥 研究生命起源",
            "小蓝莓猫咪在院子里蹦蹦跳跳。",
            "Hello world! 今天是2026年12月11日。",
            "abc123.45 123.45，\t\n，。",
            "<wo3>你好[laugh]，一不小心很好很好。",
            "龥龦 𠀀 😀 e\u0301 café", "",
        };
        for (size_t i = 0; i < cases.size(); ++i) {
            const auto words = segmenter.cut(cases[i]);
            std::string joined;
            std::cout << "case=" << i << " words=";
            for (const auto & word : words) { joined += word; std::cout << '[' << word << ']'; }
            engine::test::require(joined == cases[i], "segmentation must preserve all input bytes");
            const auto ids = tokenizer.encode(cases[i]);
            engine::test::require(ids == tokenizer.encode(cases[i]), "reused tokenizer must return identical IDs");
            std::cout << " ids=";
            for (const auto id : ids) std::cout << id << ',';
            std::cout << '\n';
        }
        for (const auto & invalid : {std::string("\xC0\xAF"), std::string("\xED\xA0\x80"),
                 std::string("\xF4\x90\x80\x80"), std::string("\xE4\xB8"), std::string("\x80")}) {
            int rejected = 0;
            try { (void)segmenter.cut(invalid); }
            catch (const std::invalid_argument &) { ++rejected; }
            try { (void)tokenizer.encode(invalid); }
            catch (const std::invalid_argument &) { ++rejected; }
            engine::test::require(rejected == 2, "Jieba and Emilia must reject malformed UTF-8 explicitly");
        }
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
