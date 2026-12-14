#include "engine/framework/tokenizers/hf_unigram.h"

#include "test_assert.h"

#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// Reference values: tests/unittests/hf_unigram_tokenizer_reference.py.

namespace {

using engine::test::require;
using engine::tokenizers::HuggingFaceUnigramTokenizer;

struct EncodeCase {
    const char * text;
    std::vector<int32_t> ids;
};

const char * const kJapaneseJson = R"json({"version": "1.0", "truncation": null, "padding": null, "added_tokens": [{"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}, {"id": 1, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}, {"id": 2, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}, {"id": 20, "content": "<whisper>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}, {"id": 21, "content": "</whisper>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}, {"id": 22, "content": "<wh", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}], "normalizer": null, "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "never", "split": false}, "post_processor": null, "decoder": null, "model": {"type": "Unigram", "unk_id": 0, "vocab": [["<unk>", 0.0], ["<s>", 0.0], ["</s>", 0.0], ["\u2581", -5.0], ["\u3053", -5.0], ["\u3093", -5.0], ["\u306b", -5.0], ["\u3061", -5.0], ["\u306f", -5.0], ["\u3053\u3093\u306b\u3061\u306f", -6.0], ["<", -5.0], [">", -5.0], ["w", -5.0], ["h", -5.0], ["i", -5.0], ["s", -5.0], ["<w", -6.0], ["\u2581\u306f", -5.5], ["<0xC3>", -7.0], ["<0xA9>", -7.0]], "byte_fallback": true}})json";
const std::vector<EncodeCase> kJapaneseCases = {
    {"\xE3\x81\x93\xE3\x82\x93\xE3\x81\xAB\xE3\x81\xA1\xE3\x81\xAF", {9}},
    {"<whisper>\xE3\x81\x93\xE3\x82\x93\xE3\x81\xAB\xE3\x81\xA1\xE3\x81\xAF</whisper>", {20, 9, 21}},
    {"\xE3\x81\x93\xE3\x82\x93<whisper>\xE3\x81\xAB\xE3\x81\xA1</whisper>\xE3\x81\xAF", {4, 5, 20, 6, 7, 21, 8}},
    {"<whispe>\xE3\x81\xAF", {22, 14, 15, 0, 11, 8}},
    {" \xE3\x81\xAF <s>\xE3\x81\x93", {17, 3, 1, 4}},
    {"\xC3\xA9\xC3\xA9x\xE3\x81\xAF", {0, 8}},
    {"x\xC3\xA9", {0}},
    {"", {}},
};
const char * const kAlwaysSplitJson = R"json({"version": "1.0", "truncation": null, "padding": null, "added_tokens": [], "normalizer": null, "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": true}, "post_processor": null, "decoder": null, "model": {"type": "Unigram", "unk_id": 0, "vocab": [["<unk>", 0.0], ["\u2581", -1.0], ["a", -1.0], ["b", -1.0], ["ab", -2.0], ["c", -1.0], ["bc", -2.0], ["abc", -3.0], ["\u2581a", -2.0], ["d", -4.0], ["d", -1.5], ["<0x7A>", -1.0]], "byte_fallback": false}})json";
const std::vector<EncodeCase> kAlwaysSplitCases = {
    {"ab", {1, 4}},
    {"abc", {1, 7}},
    {"cab", {1, 5, 4}},
    {"a b", {8, 1, 3}},
    {"xyz a", {1, 0, 8}},
    {"dd", {1, 10, 10}},
    {"abcd", {1, 7, 10}},
    {"zz", {1, 0}},
    {"a bc d", {8, 1, 6, 1, 10}},
    {"bcab", {1, 6, 4}},
};
const char * const kFirstSplitJson = R"json({"version": "1.0", "truncation": null, "padding": null, "added_tokens": [{"id": 12, "content": "bcd", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}, {"id": 13, "content": "bc d", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}, {"id": 14, "content": "ab", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}], "normalizer": null, "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "first", "split": true}, "post_processor": null, "decoder": null, "model": {"type": "Unigram", "unk_id": 0, "vocab": [["<unk>", 0.0], ["\u2581", -1.0], ["a", -1.0], ["b", -1.0], ["ab", -2.0], ["c", -1.0], ["bc", -2.0], ["abc", -3.0], ["\u2581a", -2.0], ["d", -4.0], ["d", -1.5], ["<0x7A>", -1.0]], "byte_fallback": true}})json";
const std::vector<EncodeCase> kFirstSplitCases = {
    {"ab", {4}},
    {"abc", {4, 5}},
    {"cab", {1, 5, 4}},
    {"a b", {8, 1, 3}},
    {"xyz a", {1, 0, 8}},
    {"dd", {1, 10, 10}},
    {"abcd", {4, 5, 10}},
    {"zz", {1, 11, 11}},
    {"a bc d", {8, 1, 13}},
    {"bcab", {1, 6, 4}},
};
const char * const kAlwaysWholeJson = R"json({"version": "1.0", "truncation": null, "padding": null, "added_tokens": [{"id": 12, "content": "bcd", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}, {"id": 13, "content": "bc d", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}, {"id": 14, "content": "ab", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}], "normalizer": null, "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": false}, "post_processor": null, "decoder": null, "model": {"type": "Unigram", "unk_id": 0, "vocab": [["<unk>", 0.0], ["\u2581", -1.0], ["a", -1.0], ["b", -1.0], ["ab", -2.0], ["c", -1.0], ["bc", -2.0], ["abc", -3.0], ["\u2581a", -2.0], ["d", -4.0], ["d", -1.5], ["<0x7A>", -1.0]], "byte_fallback": false}})json";
const std::vector<EncodeCase> kAlwaysWholeCases = {
    {"ab", {4}},
    {"abc", {4, 1, 5}},
    {"cab", {1, 5, 4}},
    {"a b", {8, 1, 3}},
    {"xyz a", {1, 0, 8}},
    {"dd", {1, 10, 10}},
    {"abcd", {4, 1, 5, 10}},
    {"zz", {1, 0}},
    {"a bc d", {8, 1, 13}},
    {"bcab", {1, 6, 4}},
};
const char * const kNoPreTokenizerJson = R"json({"version": "1.0", "truncation": null, "padding": null, "added_tokens": [{"id": 12, "content": "bcd", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}, {"id": 13, "content": "bc d", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}, {"id": 14, "content": "ab", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}], "normalizer": null, "pre_tokenizer": null, "post_processor": null, "decoder": null, "model": {"type": "Unigram", "unk_id": 0, "vocab": [["<unk>", 0.0], ["\u2581", -1.0], ["a", -1.0], ["b", -1.0], ["ab", -2.0], ["c", -1.0], ["bc", -2.0], ["abc", -3.0], ["\u2581a", -2.0], ["d", -4.0], ["d", -1.5], ["<0x7A>", -1.0]], "byte_fallback": false}})json";
const std::vector<EncodeCase> kNoPreTokenizerCases = {
    {"ab", {4}},
    {"abc", {4, 5}},
    {"cab", {5, 4}},
    {"a b", {2, 0, 3}},
    {"xyz a", {0, 2}},
    {"dd", {10, 10}},
    {"abcd", {4, 5, 10}},
    {"zz", {0}},
    {"a bc d", {2, 0, 13}},
    {"bcab", {6, 4}},
};

std::string ids_text(const std::vector<int32_t> & ids) {
    std::string out = "{";
    for (size_t i = 0; i < ids.size(); ++i) {
        out += (i == 0 ? "" : ", ") + std::to_string(ids[i]);
    }
    return out + "}";
}

void check(const char * name, const char * json, const std::vector<EncodeCase> & cases) {
    const HuggingFaceUnigramTokenizer tokenizer(engine::io::json::parse(json));
    for (const auto & item : cases) {
        const auto ids = tokenizer.encode(item.text);
        require(ids == item.ids, std::string(name) + " encodes \"" + item.text + "\" as " + ids_text(ids) +
                                     ", expected " + ids_text(item.ids));
    }
}

void test_lookup() {
    const HuggingFaceUnigramTokenizer tokenizer(engine::io::json::parse(kJapaneseJson));
    require(tokenizer.model_vocab_size() == 20, "model vocab size");
    require(tokenizer.unk_id() == 0, "unk id");
    require(tokenizer.token_id("<whisper>") == 20, "added token id");
    require(tokenizer.token_id("\xE2\x96\x81") == 3, "vocab piece id");
    require(!tokenizer.token_id("<missing>").has_value(), "missing token");
    require(!tokenizer.added_token_id("\xE2\x96\x81").has_value(), "a vocab piece is not an added token");
    // An added token that is also a vocab piece takes the piece's id.
    const HuggingFaceUnigramTokenizer ties(engine::io::json::parse(kFirstSplitJson));
    require(ties.added_token_id("ab") == 4, "added token of a vocab piece");
}

void require_rejected(const std::string & json, const std::string & label) {
    bool rejected = false;
    try {
        const HuggingFaceUnigramTokenizer tokenizer(engine::io::json::parse(json));
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, label + " is rejected");
}

void test_unsupported() {
    const std::string model = R"("model": {"type": "Unigram", "unk_id": 0, "vocab": [["<unk>", 0.0], ["a", -1.0]]})";
    require_rejected(R"({"normalizer": {"type": "NFKC"}, )" + model + "}", "a normalizer");
    require_rejected(R"({"pre_tokenizer": {"type": "Whitespace"}, )" + model + "}", "a Whitespace pre-tokenizer");
    require_rejected(R"({"added_tokens": [{"id": 2, "content": "x", "lstrip": true}], )" + model + "}",
                     "an lstrip added token");
    require_rejected(R"({"added_tokens": [{"id": 2, "content": "x", "normalized": true}], )" + model + "}",
                     "a normalized added token");
    require_rejected(R"({"model": {"type": "BPE", "vocab": {}, "merges": []}})", "a BPE model");
    require_rejected(R"({"model": {"type": "Unigram", "unk_id": null, "vocab": [["a", -1.0]]}})",
                     "a model without unk_id");
    bool invalid_utf8 = false;
    try {
        const HuggingFaceUnigramTokenizer tokenizer(engine::io::json::parse(kJapaneseJson));
        (void)tokenizer.encode("\xE3\x81");
    } catch (const std::invalid_argument &) {
        invalid_utf8 = true;
    }
    require(invalid_utf8, "truncated UTF-8 is rejected");
}

}  // namespace

int main() {
    try {
        check("Japanese", kJapaneseJson, kJapaneseCases);
        check("always/split", kAlwaysSplitJson, kAlwaysSplitCases);
        check("first/split", kFirstSplitJson, kFirstSplitCases);
        check("always/whole", kAlwaysWholeJson, kAlwaysWholeCases);
        check("no pre-tokenizer", kNoPreTokenizerJson, kNoPreTokenizerCases);
        test_lookup();
        test_unsupported();
        std::cout << "hf_unigram_tokenizer_test passed\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "hf_unigram_tokenizer_test failed: " << ex.what() << "\n";
        return 1;
    }
}
