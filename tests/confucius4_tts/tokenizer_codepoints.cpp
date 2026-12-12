#include "engine/models/confucius4_tts/tokenizer_text.h"
#include "engine/framework/text/codepoints.h"
#include "../unittests/test_assert.h"

#include <iostream>
#include <stdexcept>

int main(int argc, char ** argv) {
    try {
        engine::test::require(argc == 3 && std::string(argv[2]) == "--log",
            "usage: confucius4_tokenizer_codepoints_test TOKENIZER_MODEL --log");
        auto assets = std::make_shared<engine::models::confucius4_tts::ConfuciusAssets>();
        assets->resources.add_file("tokenizer_model", argv[1]);
        const engine::models::confucius4_tts::ConfuciusTextTokenizer tokenizer(assets);
        struct Case { std::string text; std::string language; int64_t budget; };
        const std::vector<Case> cases = {
            {"The morning light filled the room. We prepared for a walk!", "en", 80},
            {"他说：\"我们今天去公园散步。\"然后大家一起回家！", "zh", 80},
            {"今天我们一起去公园散步然后到河边看鸟最后回家吃饭", "zh", 8},
            {"The morning light filled the room as we prepared for a walk through the park", "en", 8},
            {"今日は公園へ行きます。😀 𠀀 e\u0301 café", "ja", 80},
            {"，。；： \t\n", "zh", 80}, {"", "zh", 80},
            {"今天我们在公园里欣赏美丽的风景大家沿着河边慢慢散步聊起过去的生活然后走到树林里面观察小鸟并在长椅上休息片刻。之后我们继续沿着小路前行一路上讨论旅行计划和最近读过的书最后决定一起回家准备晚饭。天气很好！", "zh", 80},
        };
        for (size_t i = 0; i < cases.size(); ++i) {
            engine::models::confucius4_tts::ConfuciusRequest request;
            request.text = cases[i].text;
            request.language = cases[i].language;
            request.generation.max_text_tokens_per_segment = cases[i].budget;
            const auto segments = tokenizer.segment_request(request);
            std::cout << "case=" << i << " normalized=" << tokenizer.normalize(request.text, request.language) << '\n';
            for (const auto & segment : segments) {
                engine::test::require(segment.token_ids == tokenizer.encode_prompt(segment.text, request.language),
                    "segment IDs must encode the complete language prompt");
                std::cout << "segment=" << segment.text << " ids=";
                for (const auto id : segment.token_ids) std::cout << id << ',';
                std::cout << '\n';
            }
        }
        namespace t = engine::text;
        const std::string unicode = "A中𠀀e\u0301";
        const auto pieces = t::split_codepoints(unicode);
        engine::test::require(t::count_codepoints(unicode) == 5, "count must measure scalars, not bytes or graphemes");
        engine::test::require(t::count_codepoints(std::string_view("a\0b", 3)) == 3, "count must preserve embedded NUL");
        engine::test::require(t::slice_codepoints(pieces, 1, 2) == "中𠀀", "slicing must preserve complete characters");
        engine::test::require(t::slice_codepoints(pieces, 3, 2) == "e\u0301", "slicing must not normalize combining marks");
        engine::test::require(t::slice_codepoints(pieces, pieces.size(), 0).empty(), "empty tail slice");
        engine::test::require(t::slice_codepoints(pieces, 0, pieces.size()) == unicode, "whole slice");
        bool outside = false;
        try { (void)t::slice_codepoints(pieces, pieces.size(), 1); }
        catch (const std::out_of_range &) { outside = true; }
        engine::test::require(outside, "out-of-range slicing must fail explicitly");
        for (const auto & invalid : {std::string("\xC0\xAF"), std::string("\xED\xA0\x80"),
                 std::string("\xF4\x90\x80\x80"), std::string("\xE4\xB8"), std::string("\x80")}) {
            int rejected = 0;
            try { (void)t::count_codepoints(invalid); }
            catch (const std::invalid_argument &) { ++rejected; }
            engine::models::confucius4_tts::ConfuciusRequest request;
            request.text = invalid;
            request.language = "ja";
            try { (void)tokenizer.segment_request(request); }
            catch (const std::invalid_argument &) { ++rejected; }
            engine::test::require(rejected == 2, "malformed UTF-8 must fail in counting and model segmentation");
        }
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
