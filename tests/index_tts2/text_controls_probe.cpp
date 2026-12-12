#include "engine/models/index_tts2/assets.h"
#include "engine/models/index_tts2/tokenizer_text.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/debug/trace.h"
#include "../unittests/test_assert.h"

#include <iostream>
#include <stdexcept>

int main(int argc, char ** argv) {
    if (argc != 2 && !(argc == 3 && std::string(argv[2]) == "--log")) {
        std::cerr << "usage: index_tts2_text_controls_probe /path/to/local/model [--log]\n";
        return 2;
    }
    if (argc == 3)
        engine::debug::configure_logging({true, std::nullopt});
    try {
        namespace t = engine::text;
        const t::CodepointMatchOptions han{{{0x4E00, 0x9FFF}}};
        const t::CodepointMatchOptions kana{
            {{0x3040, 0x309F}, {0x30A0, 0x30FF}}, t::CodepointMatch::SingleRange};
        engine::test::require(t::process_codepoints("hello中", han), "Han decision must include mixed text");
        engine::test::require(!t::process_codepoints("𠀀", han), "configured Han range must not expand silently");
        engine::test::require(t::process_codepoints("かな", kana), "hiragana must match");
        engine::test::require(t::process_codepoints("カナ", kana), "katakana must match");
        engine::test::require(!t::process_codepoints("かナ", kana), "mixed kana ranges must not match SingleRange");
        engine::test::require(!t::process_codepoints("", kana), "empty text must not match");
        const t::CodepointSpacingOptions spacing{{{0x4E00, 0x9FFF}}, t::CodepointRunCase::AsciiUpper};
        engine::test::require(t::process_codepoints("  hello 中world  ", spacing) == "HELLO 中 WORLD",
            "character processing must return ready-to-use spaced text");
        engine::test::require(t::process_codepoints("a  b", spacing) == "A  B", "internal run spaces must remain intact");
        engine::test::require(t::process_codepoints("e\u0301 😀", spacing) == "E\u0301 😀", "no implicit Unicode normalization");
        const t::CodepointSplitOptions split{U"。", 4,
            [](const std::string & value) { return static_cast<int64_t>(value.size()); }};
        engine::test::require(t::process_codepoints("中a。bcdef", split) ==
            std::vector<std::string>{"中a", "。", "bcde", "f"}, "segments must preserve scalars and delimiters");
        engine::test::require(t::process_codepoints(std::string_view("a\0b", 3), spacing) == std::string("A\0B", 3),
            "embedded NUL must not terminate processing");
        for (const auto & invalid : {std::string("\xC0\xAF"), std::string("\xED\xA0\x80"),
                 std::string("\xF4\x90\x80\x80"), std::string("\xE4\xB8"), std::string("\x80")}) {
            int rejected = 0;
            try { (void)t::process_codepoints(invalid, han); }
            catch (const std::invalid_argument &) { ++rejected; }
            try { (void)t::process_codepoints(invalid, spacing); }
            catch (const std::invalid_argument &) { ++rejected; }
            try { (void)t::process_codepoints(invalid, split); }
            catch (const std::invalid_argument &) { ++rejected; }
            engine::test::require(rejected == 3, "all operations must reject malformed UTF-8");
        }
        auto assets = engine::models::index_tts2::load_index_tts2_assets(argv[1]);
        engine::models::index_tts2::IndexTTS2TextTokenizer tokenizer(assets);
        const std::string text = "There are 12 apples and 24 oranges. We can share them today. Everyone gets 3 pieces.";
        const auto defaults = tokenizer.encode_for_inference(text, 120, "en");
        const auto normalized = tokenizer.encode_for_inference(text, 120, "en", true);
        engine::test::require(defaults.segment_token_ids == normalized.segment_token_ids, "explicit default must preserve tokenization");
        const auto short_segments = tokenizer.encode_for_inference(text, 12, "en");
        engine::test::require(short_segments.segment_token_ids.size() > defaults.segment_token_ids.size(), "smaller text budget must split the actual tokenizer output");
        if (tokenizer.variant() == engine::models::index_tts2::IndexTTS2Variant::kV2_5) {
            const auto raw = tokenizer.encode_for_inference(text, 120, "en", false);
            engine::test::require(raw.normalized_text.find("12") != std::string::npos, "normalization bypass must keep digits");
            engine::test::require(raw.normalized_text != normalized.normalized_text, "normalization switch must change processed text");
            std::cout << "normalized=" << normalized.normalized_text << "\nraw=" << raw.normalized_text << '\n';
        } else {
            bool rejected = false;
            try { (void)tokenizer.encode_for_inference(text, 120, "en", false); }
            catch (const std::exception &) { rejected = true; }
            engine::test::require(rejected, "2.0 must reject unsupported normalization bypass");
        }
        std::cout << "default_segments=" << defaults.segment_token_ids.size()
                  << " short_segments=" << short_segments.segment_token_ids.size() << '\n';
        // Record full token sequences and segment boundaries for migration comparisons.
        const std::vector<std::string> cases = {
            "Hello world. One sentence, then another!",
            "今天有12个苹果。Hello 世界！",
            "かな カナ 한글 𠀀 café e\u0301 😀",
            "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz",
            "",
        };
        for (size_t i = 0; i < cases.size(); ++i) {
            const auto result = tokenizer.encode_for_inference(cases[i], 12);
            std::cout << "case=" << i << " text=" << result.normalized_text << '\n';
            for (const auto & segment : result.segment_token_ids) {
                std::cout << "segment=";
                for (const auto id : segment) std::cout << id << ',';
                std::cout << '\n';
            }
        }
        if (tokenizer.variant() == engine::models::index_tts2::IndexTTS2Variant::kV2_5) {
            const auto result = tokenizer.encode_for_inference("<東京|とうきょう>、<東京|トウキョウ>。", 12, "ja");
            std::cout << "annotations=" << result.normalized_text << '\n';
            for (const auto & segment : result.segment_token_ids) {
                std::cout << "segment=";
                for (const auto id : segment) std::cout << id << ',';
                std::cout << '\n';
            }
        }
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
