// Token-level parity probe for the Chatterbox multilingual tokenizer on Chinese and
// Japanese: compares encode_chatterbox_multilingual_text against the reference
// MTLTokenizer's ids dumped by tests/chatterbox/chatterbox_reference_ids.py.
//
// Usage: chatterbox_cjk_tokens <reference_ids.json> <grapheme_mtl_merged_expanded_v1.json>
//            <Cangjie5_TC.json> [chatterbox-ja.dict]
//
// Every case must match, except two kinds that are reported but do not fail:
// Japanese with kanji (the reference reads kanji with pykakasi, audio.cpp with
// IPAdic), and Chinese when the reference ran with pkuseg (audio.cpp does not
// segment Chinese words). Each case's ids are printed as "<lang>\t<ids>" lines.
#include "engine/framework/io/json.h"
#include "engine/models/chatterbox/text_tokenizer.h"

#include <cstdio>
#include <exception>
#include <string>
#include <vector>

namespace chatterbox = engine::models::chatterbox;

int main(int argc, char ** argv) {
    if (argc < 4 || argc > 5) {
        std::fprintf(stderr,
            "usage: chatterbox_cjk_tokens <reference_ids.json> <tokenizer.json> <Cangjie5_TC.json> [chatterbox-ja.dict]\n");
        return 2;
    }
    try {
        const auto reference = engine::io::json::parse_file(argv[1]);
        chatterbox::ChatterboxMultilingualTextResources resources;
        resources.cangjie_mapping = argv[3];
        if (argc == 5) {
            resources.japanese_dictionary = argv[4];
        }
        const auto tokenizer = chatterbox::load_chatterbox_multilingual_tokenizer(argv[2], resources);
        const bool zh_segmented = reference.require("zh_segmenter").as_string() != "none";

        int failed = 0;
        int reported = 0;
        int matched = 0;
        for (const auto & item : reference.require("cases").as_array()) {
            const auto & language = item.require("lang").as_string();
            const auto & text = item.require("text").as_string();
            std::vector<int32_t> expected;
            for (const auto & id : item.require("ids").as_array()) {
                expected.push_back(static_cast<int32_t>(id.as_i64()));
            }
            std::vector<int32_t> actual;
            std::string error;
            try {
                actual = chatterbox::encode_chatterbox_multilingual_text(*tokenizer, text, language);
            } catch (const std::exception & ex) {
                error = ex.what();
            }
            std::printf("%s\t", language.c_str());
            for (size_t i = 0; i < actual.size(); ++i) {
                std::printf(i == 0 ? "%d" : " %d", actual[i]);
            }
            std::printf("%s\n", error.empty() ? "" : ("ERROR " + error).c_str());
            if (error.empty() && actual == expected) {
                ++matched;
                continue;
            }
            const bool informational = (language == "ja" && item.require("kanji").as_bool()) ||
                (language == "zh" && zh_segmented);
            (informational ? reported : failed) += 1;
            std::fprintf(stderr, "%s %s: %zu ids, reference %zu: %s\n", informational ? "differs" : "FAIL",
                language.c_str(), actual.size(), expected.size(), text.c_str());
        }
        std::fprintf(stderr, "%d matched, %d differ where a difference is expected, %d failed\n",
            matched, reported, failed);
        return failed == 0 ? 0 : 1;
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "chatterbox_cjk_tokens: %s\n", ex.what());
        return 1;
    }
}
