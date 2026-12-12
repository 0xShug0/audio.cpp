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
        };
        for (size_t i = 0; i < cases.size(); ++i) {
            engine::models::magpie_tts::MagpieTTSGenerationOptions options;
            options.language = cases[i].language;
            options.text_chunk_size = cases[i].budget;
            options.seed = 7;
            const auto result = tokenizer.tokenize(cases[i].text, options);
            engine::test::require(result.tokens == tokenizer.tokenize(cases[i].text, options).tokens,
                "reused tokenizer must preserve seeded tokenization");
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
