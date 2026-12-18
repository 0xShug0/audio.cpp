#include "engine/models/magpie_tts/tokenizer_text.h"
#include "engine/framework/model_spec/package.h"
#include "../unittests/test_assert.h"

#include <iostream>
#include <stdexcept>

int main(int argc, char ** argv) {
    try {
        engine::test::require(argc == 3 && std::string(argv[2]) == "--log",
            "usage: magpie_codepoints_test MODEL_GGUF --log");
        auto resources = engine::model_spec::load_resource_bundle_for_family(argv[1], "magpie_tts");
        engine::models::magpie_tts::MagpieTextTokenizer tokenizer(resources.model_root());
        struct Case { std::string language; std::string text; int64_t budget; };
        const std::vector<Case> cases = {
            {"en", "The morning light filled the room as we prepared for a walk.", 300},
            {"en", "River's well-known quuxword café e\u0301!", 300},
            {"de", "Äpfel, Öl und süße Grüße für die schöne Straße.", 300},
            {"zh", "今天我们一起去公园散步，然后回家吃饭。", 100},
            {"zh", "Hello世界，〇𠀀😀 café e\u0301！", 100},
            {"zh", "今天我们一起去公园散步，然后回家吃饭。明天继续一起学习。", 12},
            {"ar", "مرحبا بالعالم! Hello 123.", 300},
            {"fr", "Bonjour, nous allons au parc aujourd’hui.", 300},
            {"zh", "我们走过长江大桥，在南京市长江大桥上看风景。", 100},
            {"zh", "银行家和音乐家一起去了重庆。", 100},
        };
        for (size_t i = 0; i < cases.size(); ++i) {
            engine::models::magpie_tts::MagpieTTSGenerationOptions options;
            options.language = cases[i].language;
            options.text_chunk_size = cases[i].budget;
            options.seed = 7;
            const auto result = tokenizer.tokenize(cases[i].text, options);
            engine::test::require(result.tokens == tokenizer.tokenize(cases[i].text, options).tokens,
                "reused tokenizer must preserve seeded tokenization");
            if (cases[i].text == "我们走过长江大桥，在南京市长江大桥上看风景。") {
                // NeMo segments 南京市 / 长江大桥. Both occurrences use chang2.
                const std::vector<int32_t> expected = {
                    733,759,747,776,745,764,746,778,753,748,776,742,759,747,777,771,734,762,775,
                    755,741,734,762,774,752,734,777,756,741,736,775,806,753,735,777,746,734,746,
                    775,755,740,762,774,769,740,777,771,734,762,775,755,741,734,762,774,752,734,
                    777,756,741,736,775,769,734,762,777,743,734,746,777,739,764,762,774,755,740,
                    762,776,807,733,3358};
                engine::test::require(result.tokens == expected, "Mandarin phrase lookup crossed a Jieba boundary");
            }
            std::cout << "case=" << i << " language=" << result.language << " tokenizer=" << result.tokenizer_name << " ids=";
            for (const auto id : result.tokens) std::cout << id << ',';
            for (const auto & chunk : result.chunks) {
                std::cout << " chunk=" << chunk.text << " ids=";
                for (const auto id : chunk.tokens) std::cout << id << ',';
            }
            std::cout << '\n';
        }
        for (const auto * language : {"en", "zh", "ar"}) {
            engine::models::magpie_tts::MagpieTTSGenerationOptions options;
            options.language = language;
            for (const auto & invalid : {std::string("\xC0\xAF"), std::string("\xED\xA0\x80"),
                     std::string("\xF4\x90\x80\x80"), std::string("\xE4\xB8"), std::string("\x80")}) {
                bool rejected = false;
                try { (void)tokenizer.tokenize(invalid, options); }
                catch (const std::exception & e) { rejected = std::string(e.what()).find("UTF-8") != std::string::npos; }
                engine::test::require(rejected, "malformed UTF-8 must fail explicitly in changed tokenizer paths");
            }
        }
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
