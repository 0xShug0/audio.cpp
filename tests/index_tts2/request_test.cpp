#include "engine/models/index_tts2/request.h"
#include "engine/models/index_tts2/tokenizer_text.h"
#include "../unittests/test_assert.h"

#include <iostream>
#include <stdexcept>
#include <string>

int main() {
    namespace runtime = engine::runtime;
    using engine::models::index_tts2::IndexTTS2TextTokenizer;
    using engine::models::index_tts2::parse_index_tts2_request;
    using engine::models::index_tts2::resolve_index_tts2_language;
    using engine::test::require;
    using engine::test::require_eq;
    try {
        runtime::TaskRequest request;
        request.text_input = runtime::Transcript{"There are 12 items.", "en"};
        request.voice = runtime::VoiceCondition{
            runtime::VoiceReference{runtime::AudioBuffer{24000, 1, {0.25F}}, std::nullopt}, std::nullopt};
        const auto defaults = parse_index_tts2_request(request);
        require_eq(defaults.text_chunk_tokens, 120, "unchanged default segment budget");
        require(defaults.text_normalization, "normalization stays enabled by default");
        require_eq(defaults.language, std::string("en"), "text_input language fallback");

        request.options["language"] = "zh";
        require_eq(parse_index_tts2_request(request).language, std::string("zh"),
            "explicit options.language overrides text_input language");
        request.options["language"] = "auto";
        require_eq(parse_index_tts2_request(request).language, std::string(""),
            "options.language=auto clears language for auto-detection");
        request.options.erase("language");
        request.text_input->language = "auto";
        require_eq(parse_index_tts2_request(request).language, std::string(""),
            "text_input language=auto clears language for auto-detection");
        request.text_input->language = "";
        require_eq(parse_index_tts2_request(request).language, std::string(""),
            "empty language stays empty for auto-detection");

        // Shared language resolution matches across execution (TaskRequest)
        // and preparation (SessionPreparationRequest).
        runtime::SessionPreparationRequest prep;
        prep.text = runtime::Transcript{"123", "en"};
        require_eq(resolve_index_tts2_language(prep.options, prep.text), std::string("en"),
            "prepare text.language fallback");
        request.options.erase("language");
        request.text_input->language = "en";
        require_eq(resolve_index_tts2_language(prep.options, prep.text),
            parse_index_tts2_request(request).language,
            "prepare and execution match on transcript language fallback");

        prep.options["language"] = "zh";
        request.options["language"] = "zh";
        require_eq(resolve_index_tts2_language(prep.options, prep.text), std::string("zh"),
            "prepare options.language overrides text.language");
        require_eq(resolve_index_tts2_language(prep.options, prep.text),
            parse_index_tts2_request(request).language,
            "prepare and execution match on options.language override");

        prep.options["language"] = "auto";
        request.options["language"] = "auto";
        require_eq(resolve_index_tts2_language(prep.options, prep.text), std::string(""),
            "prepare options.language=auto clears language for auto-detection");
        require_eq(resolve_index_tts2_language(prep.options, prep.text),
            parse_index_tts2_request(request).language,
            "prepare and execution match on options.language=auto");

        prep.options.erase("language");
        prep.text->language = "  ZH  ";
        require_eq(resolve_index_tts2_language(prep.options, prep.text), std::string("zh"),
            "prepare text.language is trimmed and lowercased");
        prep.text->language = "auto";
        require_eq(resolve_index_tts2_language(prep.options, prep.text), std::string(""),
            "prepare text.language=auto clears language for auto-detection");
        prep.text = std::nullopt;
        require_eq(resolve_index_tts2_language(prep.options, prep.text), std::string(""),
            "prepare without text or option defaults to empty language");
        prep.options["language"] = "ja";
        require_eq(resolve_index_tts2_language(prep.options, prep.text), std::string("ja"),
            "prepare options.language works without transcript");

        request.options.erase("language");
        request.text_input->language = "";

        // Auto-language inference matches official IndexTTS use_chinese():
        // Han characters or absence of ASCII Latin letters -> "zh", otherwise "en".
        for (const char * zh_case : {
                 "123",
                 "2026",
                 "10086",
                 "3.14",
                 "100%",
                 "2026-12-31",
                 "测试文本 123",
                 "第3章",
                 "2026年",
                 "我在用 iPhone 16"}) {
            require_eq(IndexTTS2TextTokenizer::infer_auto_language(zh_case), std::string("zh"),
                std::string("auto language zh for: ") + zh_case);
        }
        for (const char * en_case : {
                 "iPhone 16",
                 "Hello 123",
                 "There are 12 items."}) {
            require_eq(IndexTTS2TextTokenizer::infer_auto_language(en_case), std::string("en"),
                std::string("auto language en for: ") + en_case);
        }

        request.options["text_chunk_tokens"] = "60";
        request.options["text_normalization"] = "false";
        const auto custom = parse_index_tts2_request(request);
        require_eq(custom.text_chunk_tokens, 60, "custom segment budget");
        require(!custom.text_normalization, "explicit normalization bypass");
        for (const auto & value : {"0", "-1", "601", "1.5", "invalid"}) {
            request.options["text_chunk_tokens"] = value;
            bool rejected = false;
            try { (void)parse_index_tts2_request(request); }
            catch (const std::exception &) { rejected = true; }
            require(rejected, std::string("invalid segment budget: ") + value);
        }
        request.options["text_chunk_tokens"] = "600";
        require_eq(parse_index_tts2_request(request).text_chunk_tokens, 600, "upper segment budget");
        request.options["text_normalization"] = "invalid";
        bool rejected = false;
        try { (void)parse_index_tts2_request(request); }
        catch (const std::exception &) { rejected = true; }
        require(rejected, "invalid normalization boolean");
        std::cout << "index_tts2 request test passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
