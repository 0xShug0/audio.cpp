// PocketTTS Small text chunking against the decimal-number cases of the reference's tests
// (pocket-tts tests/test_split_sentences.py at 4cc57533, the revision the PocketTTS Small
// reference harness pins). tokenizers/tokenizer-1.model is the tokenizer of the PocketTTS
// Small packages.
#include "engine/framework/tokenizers/sentencepiece.h"
#include "engine/models/pocket_tts_small/assets.h"
#include "engine/models/pocket_tts_small/conditioning.h"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using engine::models::pocket_tts_small::Assets;
using engine::models::pocket_tts_small::TextConditioner;

std::string join(const std::vector<std::string> & chunks) {
    std::string out;
    for (const auto & chunk : chunks) {
        out += "[" + chunk + "]";
    }
    return out;
}

void expect_chunks(
    const Assets & assets,
    const std::string & text,
    int64_t max_tokens,
    const std::vector<std::string> & expected) {
    const auto chunks = TextConditioner().split_into_sentence_chunks(assets, text, max_tokens);
    if (chunks != expected) {
        throw std::runtime_error(
            "\"" + text + "\" at " + std::to_string(max_tokens) + " tokens: expected " + join(expected) + ", got " +
            join(chunks));
    }
}

// A period followed by a space ends a sentence, even between two numbers: only the tokens
// next to the period are decoded, so the space is still there.
void test_sentence_end_between_numbers(const Assets & assets) {
    expect_chunks(assets, "I counted to 3. 14 people were there.", 10, {"I counted to 3.", "14 people were there."});
}

// "... $822.95," would become the chunk "... $822.95." and the model would stop before the
// decimals, so a segment that ends on a decimal number stays with the next one.
void test_no_chunk_ends_on_a_decimal_number(const Assets & assets) {
    expect_chunks(
        assets,
        "The decision will be processed by the S C H E L L I N G department and the result "
        "will be a reimbursement of $822.95, which should be reflected in your account within "
        "a few business days.",
        50,
        {"The decision will be processed by the S C H E L L I N G department and the result "
         "will be a reimbursement of $822.95, which should be reflected in your account within "
         "a few business days."});
    expect_chunks(
        assets,
        "Sure, I can walk you through the procedure, the solution we typically offer includes "
        "an onsite technician visit, and the standard service fee is $286.50, our team "
        "coordinates with the IRM and CPAM divisions to ensure compliance.",
        50,
        {"Sure, I can walk you through the procedure, the solution we typically offer includes "
         "an onsite technician visit,",
         "and the standard service fee is $286.50, our team coordinates with the IRM and CPAM "
         "divisions to ensure compliance."});
    expect_chunks(
        assets,
        "The value is 3.14. The next value is larger. And the third one is the largest.",
        10,
        {"The value is 3.14. The next value is larger.", "And the third one is the largest."});
}

// Decimal numbers stay whole, and text without them is split as before.
void test_unchanged_splits(const Assets & assets) {
    expect_chunks(assets, "Pi is 3.14 and e is 2.718.", 50, {"Pi is 3.14 and e is 2.718."});
    expect_chunks(assets, "Version 2.0 is out. Pi is 3.14.", 50, {"Version 2.0 is out. Pi is 3.14."});
    expect_chunks(
        assets,
        "The average human body temperature is 98.6°F, which is a common decimal used in medicine. "
        "Pi is 3.14 and e is 2.718.",
        20,
        {"The average human body temperature is 98.6°F,",
         "which is a common decimal used in medicine.",
         "Pi is 3.14 and e is 2.718."});
    expect_chunks(
        assets, "First sentence here. Second sentence here. Third one.", 10,
        {"First sentence here.", "Second sentence here.", "Third one."});
    expect_chunks(
        assets, "We met in 2008. It was raining. The bus was late.", 8,
        {"We met in 2008.", "It was raining.", "The bus was late."});
}

}  // namespace

int main() {
    try {
        Assets assets;
        assets.tokenizer_pieces = engine::tokenizers::load_sentencepiece_model(
            std::filesystem::path(ENGINE_TEST_ASSET_ROOT) / "tokenizers" / "tokenizer-1.model");
        test_sentence_end_between_numbers(assets);
        test_no_chunk_ends_on_a_decimal_number(assets);
        test_unchanged_splits(assets);
    } catch (const std::exception & error) {
        std::cerr << "pocket_tts_small_text_chunking_test failed: " << error.what() << "\n";
        return 1;
    }
    std::cout << "pocket_tts_small_text_chunking_test passed\n";
    return 0;
}
