#include "engine/community_models/voxcpm1/assets.h"
#include "engine/community_models/voxcpm1/tokenizer_text.h"
#include "engine/models/voxcpm2/assets.h"
#include "engine/models/voxcpm2/tokenizer_text.h"
#include "engine/framework/text/codepoints.h"
#include "../unittests/test_assert.h"

#include <iostream>
#include <stdexcept>

// Compare complete tokenizer outputs before/after codepoint-stage migrations.
// Model assets are supplied explicitly; no machine-specific fixture paths.
int main(int argc, char ** argv) {
    try {
        if (argc != 4 || std::string(argv[3]) != "--log") {
            throw std::invalid_argument("usage: voxcpm_tokenizer_codepoints_test VOXCPM1_MODEL VOXCPM2_MODEL --log");
        }
        const engine::community_models::voxcpm1::VoxCPM1TextTokenizer v1(
            engine::community_models::voxcpm1::load_voxcpm1_assets(argv[1]));
        const engine::models::voxcpm2::VoxCPM2TextTokenizer v2(engine::models::voxcpm2::load_voxcpm2_assets(argv[2]));
        const std::vector<std::string> cases = {
            "The morning light filled the room as we prepared for a walk through the park.",
            "今天我们一起去公园散步，然后回家吃饭。",
            "中", "中文𠀀", "㐀中豈𠀀", "中文 test かな 한글 😀",
            "café e\u0301 \U0010FFFF", "  a  b\n", "", "<|audio_start|>中文<|audio_end|>",
        };
        const auto run = [&](const auto & tokenizer, const char * family) {
            for (size_t i = 0; i < cases.size(); ++i) {
                const auto ids = tokenizer.encode(cases[i]);
                engine::test::require(ids == tokenizer.encode(cases[i]), "repeat token IDs must match");
                std::cout << family << " case=" << i << " ids=";
                for (const auto id : ids) std::cout << id << ',';
                if (!cases[i].empty()) {
                    const auto prompt = tokenizer.build_prompt(cases[i]);
                    engine::test::require(prompt.text == cases[i], "prompt text must remain unchanged");
                    std::cout << " prompt=";
                    for (const auto id : prompt.input_ids) std::cout << id << ',';
                }
                std::cout << '\n';
            }
        };
        run(v1, "voxcpm1");
        run(v2, "voxcpm2");
        namespace t = engine::text;
        const std::vector<t::CodepointRange> cjk{
            {0x4E00, 0x9FFF}, {0x3400, 0x4DBF}, {0xF900, 0xFAFF}, {0x20000, 0x2A6DF}};
        engine::test::require(t::split_codepoints("中㐀豈𠀀", cjk) ==
            std::vector<std::string>{"中", "㐀", "豈", "𠀀"}, "selected ranges must return ready-to-use pieces");
        engine::test::require(t::split_codepoints("中", cjk) == std::vector<std::string>{"中"},
            "single-character expansion decisions belong to the tokenizer");
        for (const auto & value : {"", "中", "中文a", "中かな", "中\U0002A6E0"}) {
            engine::test::require(t::split_codepoints(value, cjk).size() < 2, "minimum length and exact CJK ranges must apply");
        }
        engine::test::require(t::split_codepoints("e\u0301😀") ==
            std::vector<std::string>{"e", "\u0301", "😀"}, "pieces must preserve scalars without normalization");
        engine::test::require(t::split_codepoints(std::string_view("a\0b", 3)) ==
            std::vector<std::string>{"a", std::string(1, '\0'), "b"}, "embedded NUL must be preserved");
        for (const auto & value : {std::string("\xC0\xAF"), std::string("\xED\xA0\x80"),
                 std::string("\xF4\x90\x80\x80"), std::string("\xE4\xB8"), std::string("\x80")}) {
            int rejected = 0;
            try { (void)t::split_codepoints(value); }
            catch (const std::invalid_argument &) { ++rejected; }
            try { (void)t::split_codepoints(std::string("x") + value, cjk); }
            catch (const std::invalid_argument &) { ++rejected; }
            try { (void)v1.encode(value); }
            catch (const std::invalid_argument &) { ++rejected; }
            try { (void)v2.encode(value); }
            catch (const std::invalid_argument &) { ++rejected; }
            engine::test::require(rejected == 4, "malformed input must fail explicitly in both tokenizers and stage operations");
        }
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
