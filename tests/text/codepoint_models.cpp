#include "engine/community_models/audio8_tts/prompt_builder.h"
#include "engine/framework/model_spec/package.h"
#include "engine/models/chatterbox/text_tokenizer.h"
#include "../unittests/test_assert.h"

#include <iostream>
#include <stdexcept>

int main(int argc, char ** argv) {
    try {
        engine::test::require(argc == 4 && std::string(argv[3]) == "--log",
            "usage: text_codepoint_models_test AUDIO8_GGUF CHATTERBOX_GGUF --log");
        namespace a = engine::models::audio8_tts;
        namespace c = engine::models::chatterbox;
        const auto assets = a::load_audio8_tts_assets(argv[1]);
        const a::Audio8TtsPromptBuilder builder(assets, a::Audio8TtsTextTokenizer(assets));
        auto resources = engine::model_spec::load_resource_bundle_for_family(argv[2], "chatterbox");
        const auto tokenizer = c::load_chatterbox_english_tokenizer(resources.require_file("english_tokenizer"));
        const std::vector<std::string> cases = {
            "The morning light filled the room as we prepared for a walk.",
            "今天\n明天 一起散步。", "今天 \t\n 明天", "Hello\n世界！",
            "A\u2000B\u2028C\u0085D", std::string("A") + '\x01' + "B\u200B\uFEFFC",
            "𠀀 😀 café e\u0301", "Hello [START] world [STOP]!",
        };
        for (size_t i = 0; i < cases.size(); ++i) {
            a::Audio8TtsRequest request;
            request.text = cases[i];
            std::vector<a::Audio8TtsCodes> codes;
            std::optional<a::Audio8TtsConversationTurn> previous;
            if (i == 0) {
                request.references.push_back({std::nullopt, "参考\n录音", ""});
                a::Audio8TtsCodes reference;
                reference.codebooks = assets->config.fast.num_codebooks;
                reference.frames = 2;
                reference.codes.assign(static_cast<size_t>(reference.codebooks * reference.frames), 1);
                codes.push_back(reference);
                previous = a::Audio8TtsConversationTurn{"Earlier\nwords.", reference};
            }
            const auto result = builder.build(request, codes, previous);
            engine::test::require(result.matrix == builder.build(request, codes, previous).matrix,
                "reused Audio8 builder must preserve prompt matrix");
            std::cout << "audio8 case=" << i << " rows=" << result.codebook_rows << " steps=" << result.steps << " matrix=";
            for (const auto id : result.matrix) std::cout << id << ',';
            const auto ids = c::encode_chatterbox_english_text(*tokenizer, cases[i]);
            engine::test::require(ids == c::encode_chatterbox_english_text(*tokenizer, cases[i]),
                "reused Chatterbox tokenizer must preserve IDs");
            std::cout << " chatterbox=";
            for (const auto id : ids) std::cout << id << ',';
            std::cout << '\n';
        }
        for (const auto & invalid : {std::string("\xC0\xAF"), std::string("\xED\xA0\x80"),
                 std::string("\xF4\x90\x80\x80"), std::string("\xE4\xB8"), std::string("\x80")}) {
            a::Audio8TtsRequest request;
            request.text = invalid;
            bool rejected = false;
            try { (void)builder.build(request, {}, std::nullopt); }
            catch (const std::invalid_argument &) { rejected = true; }
            engine::test::require(rejected, "Audio8 must reject malformed UTF-8 instead of replacing it silently");
        }
        for (const auto & empty : {std::string(""), std::string(" \t\n"), std::string(1, '\x01')}) {
            a::Audio8TtsRequest request;
            request.text = empty;
            bool rejected = false;
            try { (void)builder.build(request, {}, std::nullopt); }
            catch (const std::runtime_error & e) { rejected = std::string(e.what()).find("empty") != std::string::npos; }
            engine::test::require(rejected, "Audio8 must still reject empty or fully removed text");
        }
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
