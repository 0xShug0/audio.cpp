#include "engine/models/magpie_tts/tokenizer_text.h"
#include "engine/framework/model_spec/package.h"
#include "../unittests/test_assert.h"

#include "engine/framework/text/pronunciation/lexicon.h"
#include <iostream>
#include <stdexcept>

int main(int argc, char ** argv) {
    try {
        engine::test::require(argc == 3 && std::string(argv[2]) == "--log",
            "usage: magpie_codepoints_test MODEL_GGUF --log");
        auto resources = engine::model_spec::load_resource_bundle_for_family(argv[1], "magpie_tts");
        engine::models::magpie_tts::MagpieTextTokenizer tokenizer(resources.model_root());
        using namespace engine::text;
        const PronunciationLexicon variants({LexiconFormat::CmuIpa, LexiconConfig::Inflection::None,
            LexiconConfig::Keys::LatinUpper}, {"AARONSON  ˈɛ ɹ ə n s ə n\nAARONSON(2)  ˈɑɹənsən\nREAD  ɹiːd\n", {}, " read\r\n"});
        const auto resolved = variants.resolve("aaronson read");
        engine::test::require(resolved.at(0).value == "ˈɛɹənsən" &&
            resolved.at(2).kind == PronunciationSpan::Kind::Unresolved, "first pronunciation and heteronym priority");
        engine::models::magpie_tts::MagpieTTSGenerationOptions german;
        german.language = "de";
        german.seed = 7;
        const auto upper = tokenizer.tokenize("ABFLUSS", german).tokens;
        engine::test::require(upper == tokenizer.tokenize("Abfluß", german).tokens &&
            upper != tokenizer.tokenize("Abfluss", german).tokens, "German uppercase alias and original spellings");
        struct Case {
            std::string language;
            std::string text;
            int64_t budget;
            std::vector<int32_t> expected = {};
        };
        // Golden IDs cover Jieba boundaries, adjacent initials and the restricted
        // Spanish and Portuguese IPA casing used by the multilingual 357M package.
        std::vector<Case> cases = {
            {"en", "The morning light filled the room as we prepared for a walk.", 300},
            {"en", "River's well-known quuxword café e\u0301!", 300},
            {"de", "Äpfel, Öl und süße Grüße für die schöne Straße.", 300},
            {"zh", "今天我们一起去公园散步，然后回家吃饭。", 100},
            {"zh", "Hello世界，〇𠀀😀 café e\u0301！", 100},
            {"zh", "今天我们一起去公园散步，然后回家吃饭。明天继续一起学习。", 12},
            {"ar", "مرحبا بالعالم! Hello 123.", 300},
            {"fr", "Bonjour, nous allons au parc aujourd’hui.", 300},
            {"zh", "我们走过长江大桥，在南京市长江大桥上看风景。", 100, {
                733,759,747,776,745,764,746,778,753,748,776,742,759,747,777,771,734,762,
                775,755,741,734,762,774,752,734,777,756,741,736,775,806,753,735,777,746,
                734,746,775,755,740,762,774,769,740,777,771,734,762,775,755,741,734,762,
                774,752,734,777,756,741,736,775,769,734,762,777,743,734,746,777,739,764,
                762,774,755,740,762,776,807,733,3358,
            }},
            {"zh", "银行家和音乐家一起去了重庆。", 100},
        };
        cases.push_back({"en", "A   B C, I - -- a—b don’t ’ café!", 300, {
                22,93,23,93,24,5,93,90,50,84,93,6,93,6,6,93,90,88,
                90,51,56,93,90,52,62,87,61,65,93,2,93,24,22,27,73,0,
                3358,
            }});
        for (int length : {512, 1024, 2048}) {
            std::string mixed;
            for (int n = 0; n < length / 16; ++n) mixed += "A B café—don’t! ";
            cases.push_back({"en", mixed, 300});
        }
        cases.insert(cases.end(), {
            {"es", "¿Dónde está el niño? ¡Mañana, pingüino, corazón y acción!", 18, {
                580,545,495,505,495,496,580,523,535,536,571,520,580,571,523,529,580,3358,
                580,505,500,506,491,580,542,504,492,492,505,492,485,580,3358,580,533,572,
                526,558,561,537,571,526,531,532,485,580,494,506,509,492,517,505,580,3358,
                580,516,580,492,494,494,500,505,480,580,3358,
            }},
            {"pt-BR", "Olá! São Paulo, coração, maçã, café e você.", 18, {
                1125,1082,1079,1119,1070,1017,1125,1037,1033,1125,1083,1119,1070,1114,1079,1114,1061,1125,
                3358,1125,1021,1033,1036,1019,1033,1061,1125,1031,1019,1061,1125,3358,1125,1078,1070,1074,
                1119,1105,1125,1119,1073,1125,1088,1082,1085,1119,1073,1063,1125,3358,
            }},
            {"hi", "मैं दिल्ली में हूँ। Hello, India!", 14},
            {"ar-AE", " أنا  هنا،  hello! مرحباً؟ ", 12},
            {"ar-SA", "العَرَبِيَّة 123 ’ ؟", 12},
            {"it", "Una città. Ciao!", 10},
            {"ko", "안녕하세요. Hello!", 10},
            {"vi", "Xin chào thế giới.", 10},
            {"de", "A B C — süß, Fußball! Ä Ö Ü. 'ß' groß", 16},
            {"en", "  a - b!? 'a'   X  I! Foo--bar's café.  ", 12},
            {"en", "Alice’s cats, dogs' toys, W-X-Y, x---y, --a-b--, don’t, lead and read.", 22},
            {"de", "Fußball-Fans, Straße, ß, ÖL und déjà-vu. ABC -- A B.", 20},
            {"es", "  ¡¿Hola?!   perro—gato, niñas y niños…  ", 16},
            {"ar-MSA", "  أهلاً  🙂  بكم؟  hello’world!  ", 12},
        });
        // Compare NeMo's suffix against the dictionary stem before EOS.
        const auto possessive = [&](const std::string & stem, std::initializer_list<int32_t> suffix) {
            engine::models::magpie_tts::MagpieTTSGenerationOptions options;
            options.language = "en";
            options.seed = 7;
            auto expected = tokenizer.tokenize(stem, options).tokens;
            engine::test::require(expected.size() > 1, "missing English dictionary stem");
            expected.insert(expected.end() - 1, suffix);
            cases.push_back({"en", stem + "'s", 300, std::move(expected)});
        };
        possessive("airport", {64});   // s
        possessive("Jones", {84, 69}); // ɪz
        for (size_t i = 0; i < cases.size(); ++i) {
            engine::models::magpie_tts::MagpieTTSGenerationOptions options;
            options.language = cases[i].language;
            options.text_chunk_size = cases[i].budget;
            options.seed = 7;
            const auto result = tokenizer.tokenize(cases[i].text, options);
            engine::test::require(result.tokens == tokenizer.tokenize(cases[i].text, options).tokens,
                "reused tokenizer must preserve seeded tokenization");
            if (!cases[i].expected.empty()) {
                engine::test::require(result.tokens == cases[i].expected,
                    "Unexpected token IDs for " + cases[i].language + ": " + cases[i].text);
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
