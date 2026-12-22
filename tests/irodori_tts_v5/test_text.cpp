#include "engine/models/irodori_tts_v5/text.h"

#include "engine/framework/runtime/errors.h"
#include "test_assert.h"

#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

// Reference values: tests/irodori_tts_v5/generate_text_reference.py.

namespace {

using namespace engine::models::irodori_tts_v5;
using engine::test::require;

struct TextCase {
    const char * input;
    const char * expected;
};

const TextCase kNormalizeCases[] = {
    {"\xE3\x80\x8C\xE3\x81\x93\xE3\x82\x93\xE3\x81\xAB\xE3\x81\xA1\xE3\x81\xAF<whisper>\xE2\x80\xA6\xE2\x80\xA6\xE2\x80\xA6\xE2\x80\xA6\xE3\x81\x95\xE3\x82\x88\xE3\x81\xAA\xE3\x82\x89</whisper>\xE3\x80\x8D", "\xE3\x81\x93\xE3\x82\x93\xE3\x81\xAB\xE3\x81\xA1\xE3\x81\xAF<whisper>\xE2\x80\xA6\xE2\x80\xA6\xE3\x81\x95\xE3\x82\x88\xE3\x81\xAA\xE3\x82\x89</whisper>"},
    {"\xE3\x83\x86\xE3\x82\xB9\xE3\x83\x88\x09[\xE7\xAC\x91\xE3\x81\x84\xE5\xA3\xB0]\xE3\x80\x80\xE3\x81\xA7\xE3\x81\x99\xEF\xBC\x9F\xEF\xBC\x81", "\xE3\x83\x86\xE3\x82\xB9\xE3\x83\x88 [\xE7\xAC\x91\xE3\x81\x84\xE5\xA3\xB0] \xE3\x81\xA7\xE3\x81\x99\x3F!"},
    {"A\xE2\x80\x90""B\xE2\x88\x92""C\xE2\x80\x95""D\xE3\x80\x9C""E\xEF\xBD\x9E\xE2\x80\x94\xE2\x80\x93", "A-B-C\xE2\x80\x94""D\xE3\x83\xBC""E\xE3\x83\xBC\xE2\x80\x94\xE2\x80\x93"},
    {"[n]\xE6\x94\xB9\xE8\xA1\x8C\x5C[n\x5C]\xE3\x81\xA7\xE3\x81\x99", "[n]\xE6\x94\xB9\xE8\xA1\x8C\x5C[n\x5C]\xE3\x81\xA7\xE3\x81\x99"},
    {"<laugh>\xE3\x81\xAF\xE3\x81\xAF\xE3\x81\xAF<a<b>", "<laugh>\xE3\x81\xAF\xE3\x81\xAF\xE3\x81\xAF<a<b>"},
    {"\xEF\xBC\x91\xEF\xBC\x92\xEF\xBC\x93\xEF\xBC\xA1\xEF\xBC\xA2\xEF\xBC\xA3...\xE3\x81\xA8..\xE3\x81\xA8\xEF\xBC\x9B;", "123ABC\xE2\x80\xA6\xE3\x81\xA8\xE2\x80\xA6\xE3\x81\xA8;;"},
    {"\xE2\x99\xA5\xE2\x97\x8F\xE2\x97\xAF\xE3\x80\x87\xE2\x96\xBC\xE2\x91\xA0", "\xE2\x99\xA1\xE2\x97\x8B\xE2\x97\x8B\xE2\x97\x8B"},
    {"\xEF\xBC\x88<slow>\xE3\x82\x86\xE3\x81\xA3\xE3\x81\x8F\xE3\x82\x8A</slow>\xEF\xBC\x89", "<slow>\xE3\x82\x86\xE3\x81\xA3\xE3\x81\x8F\xE3\x82\x8A</slow>"},
    {"\xE3\x80\x8C""a\xE3\x80\x8D\xE3\x80\x8C""b\xE3\x80\x8D", "\xE3\x80\x8C""a\xE3\x80\x8D\xE3\x80\x8C""b\xE3\x80\x8D"},
    {"\xEE\x80\x80<soft>x</soft>", "\xEE\x80\x80<soft>x</soft>"},
};

const TextCase kDropoutCases[] = {
    {"<whisper>\xE3\x81\x93\xE3\x82\x93\xE3\x81\xAB\xE3\x81\xA1\xE3\x81\xAF</whisper>", "\xE3\x81\x93\xE3\x82\x93\xE3\x81\xAB\xE3\x81\xA1\xE3\x81\xAF"},
    {"[sigh] \xE3\x81\xAF\xE3\x81\x84", " \xE3\x81\xAF\xE3\x81\x84"},
    {"[sigh]", nullptr},
    {"<soft> </soft>", nullptr},
    {"\xE3\x82\xBF\xE3\x82\xB0\xE3\x81\xAA\xE3\x81\x97", nullptr},
    {"a[b<c>d]e", "ae"},
};

const char * const kTokenizerJson = R"json({"version": "1.0", "truncation": null, "padding": null, "added_tokens": [{"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}, {"id": 1, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}, {"id": 2, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}, {"id": 3, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}, {"id": 28, "content": "<whisper>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}, {"id": 29, "content": "</whisper>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}, {"id": 30, "content": "<soft>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}, {"id": 31, "content": "</soft>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}], "normalizer": null, "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "never", "split": false}, "post_processor": null, "decoder": null, "model": {"type": "Unigram", "unk_id": 0, "vocab": [["<unk>", 0.0], ["<s>", 0.0], ["</s>", 0.0], ["<pad>", 0.0], ["\u2581", -5.0], ["\u3053", -5.0], ["\u3093", -5.0], ["\u306b", -5.0], ["\u3061", -5.0], ["\u306f", -5.0], ["\u3053\u3093\u306b\u3061\u306f", -6.0], ["<", -5.0], [">", -5.0], ["/", -5.0], ["w", -5.0], ["h", -5.0], ["i", -5.0], ["s", -5.0], ["p", -5.0], ["e", -5.0], ["r", -5.0], ["o", -5.0], ["f", -5.0], ["t", -5.0], ["<w", -6.0], ["\u2581\u306f", -5.5], ["[", -5.0], ["]", -5.0]], "byte_fallback": true}})json";

struct TokenizeCase {
    const char * text;
    std::vector<int32_t> ids;
};

const std::vector<TokenizeCase> & tokenize_cases() {
    static const std::vector<TokenizeCase> cases = {
        {"\xE3\x81\x93\xE3\x82\x93\xE3\x81\xAB\xE3\x81\xA1\xE3\x81\xAF", {1, 10}},
        {"<whisper>\xE3\x81\x93\xE3\x82\x93\xE3\x81\xAB\xE3\x81\xA1\xE3\x81\xAF</whisper>", {1, 28, 10, 29}},
        {"\xE3\x81\x93\xE3\x82\x93<whisper>\xE3\x81\xAB\xE3\x81\xA1</whisper>\xE3\x81\xAF", {1, 5, 6, 28, 7, 8, 29, 9}},
        {"<whisper><soft>\xE3\x81\x93</soft></whisper>", {1, 28, 30, 5, 31, 29}},
        {"<whispe>\xE3\x81\xAF", {1, 24, 15, 16, 17, 18, 19, 12, 9}},
        {" \xE3\x81\xAF <s>\xE3\x81\x93", {1, 25, 4, 1, 5}},
        {"<soft>", {1, 30}},
    };
    return cases;
}

void test_normalization() {
    for (const auto & item : kNormalizeCases) {
        require(normalize_v5_text(item.input) == item.expected,
                std::string("v5 normalization of ") + item.input);
    }
    require(strip_python_whitespace("\xE3\x80\x80 a b\t\n") == "a b", "Python strip");
    require(strip_python_whitespace("\x1C\u00A0a\u3000b\u2029") == "a\u3000b", "trim edges only");
    require(normalize_v5_text("[\u2460\t]\u2460\u2465\u2466") == "[\u2460\t]7", "protected tags and range endpoints");
    require(normalize_v5_text("\uE000[one]<two>…①……[three]") == "\uE000[one]<two>……[three]",
            "adjacent annotations, marker collision and deleted symbol in ellipsis run");
    bool rejected = false;
    try {
        (void)strip_python_whitespace("a\xED\xA0\x80");
    } catch (const engine::runtime::InvalidRequestError &) {
        rejected = true;
    }
    require(rejected, "malformed input must remain a request error");
}

void test_tag_dropout() {
    for (const auto & item : kDropoutCases) {
        const auto result = v5_tag_dropout_text(item.input);
        if (item.expected == nullptr) {
            require(!result.has_value(), std::string("no tag-drop text for ") + item.input);
        } else {
            require(result.has_value() && *result == item.expected,
                    std::string("tag-drop text of ") + item.input);
        }
    }
}

void test_added_tokens() {
    using engine::tokenizers::HuggingFaceUnigramTokenizer;
    const auto unigram = std::make_shared<const HuggingFaceUnigramTokenizer>(engine::io::json::parse(kTokenizerJson));
    IrodoriV5Config config;
    config.text_vocab_size = 28;
    config.text_special_tokens = {"<whisper>", "</whisper>", "<soft>", "</soft>"};
    const IrodoriV5Tokenizer tokenizer(unigram, config);
    for (const auto & item : tokenize_cases()) {
        require(tokenizer.encode(item.text) == item.ids, std::string("v5 tokens of ") + item.text);
    }
    // The model's special tokens must sit at text_vocab_size + index.
    config.text_special_tokens = {"<soft>", "</soft>"};
    bool rejected = false;
    try {
        const IrodoriV5Tokenizer mismatched(unigram, config);
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "special token ids that do not follow the vocab are rejected");
}

}  // namespace

int main() {
    try {
        test_normalization();
        test_tag_dropout();
        test_added_tokens();
        std::cout << "irodori_tts_v5_text_test passed\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "irodori_tts_v5_text_test failed: " << ex.what() << "\n";
        return 1;
    }
}
