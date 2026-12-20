#include "engine/models/pocket_tts/assets.h"
#include "engine/models/pocket_tts/routing.h"
#include "engine/models/pocket_tts/text_conditioner.h"

#include "test_assert.h"

#include <exception>
#include <iostream>
#include <string>

namespace {

namespace pocket_tts = engine::models::pocket_tts;

struct Case {
    const char * text;
    const char * prepared;
};

void require_prepared(
    const pocket_tts::PocketTTSModelConfig & config,
    const Case & c,
    const std::string & label,
    pocket_tts::PromptPunctuation punctuation = pocket_tts::PromptPunctuation::PocketTTS) {
    const std::string actual = pocket_tts::prepare_prompt_text(config, c.text, punctuation);
    engine::test::require(
        actual == c.prepared,
        label + " prompt for '" + c.text + "': expected '" + c.prepared + "' actual '" + actual + "'");
}

// Expected values are pocket-tts prepare_text_prompt with the settings of
// myned-ai/pocket-tts-greek greek.yaml (append_terminal_punctuation: false).
void test_greek_prompt_matches_reference() {
    pocket_tts::PocketTTSModelConfig config;
    config.append_terminal_punctuation = false;
    const Case cases[] = {
        {"καλημέρα σας", "Καλημέρα σας"},
        {"έλα εδώ", "Έλα εδώ"},
        // ";" is the Greek question mark and must survive.
        {"Τι κάνεις;", "Τι κάνεις;"},
        {"σήμερα; ναι", "Σήμερα; ναι"},
        // str.upper() has no precomposed capital for ΐ.
        {"ΐσως", "Ϊ́σως"},
        {"ύστερα, είπε,", "Ύστερα, είπε,"},
        {"ωραία\nμέρα", "Ωραία μέρα"},
        {"Ήδη.", "Ήδη."},
        // audio.cpp skips opening quotes before upper-casing, as for the other languages.
        {"«γεια», είπε", "«Γεια», είπε"},
    };
    for (const auto & c : cases) {
        require_prepared(config, c, "greek");
    }
}

// The default settings keep the reference terminal punctuation step.
void test_default_prompt_unchanged() {
    const pocket_tts::PocketTTSModelConfig config;
    const Case cases[] = {
        {"hello there", "Hello there."},
        {"ßeta", "SSeta."},
        {"ﬃrst", "FFIrst."},
        {"привет", "Привет."},
        {"hello    there", "Hello  there."},
        {"\u3000hello\tthere\u00a0", "Hello\tthere."},
        {"état", "État."},
        {"wait,", "Wait."},
        {"Τι κάνεις;", "Τι κάνεις."},
        {"καλημέρα σας", "Καλημέρα σας."},
    };
    for (const auto & c : cases) {
        require_prepared(config, c, "default");
    }
}

// Expected values are xn-ptts prepare_text_prompt_edge_cases (ptts/src/tts_model.rs): a final
// letter or digit gets the full stop of its script, any other ending is kept.
void test_phonon_prompt_matches_reference() {
    const pocket_tts::PocketTTSModelConfig config;
    const Case cases[] = {
        // Keep the Phonon checkpoint input stable when PocketTTS expands initials.
        {"ß ist ein Buchstabe", "ß ist ein Buchstabe."},
        {"ﬃrst", "ﬃrst."},
        {"привет мир", "привет мир."},
        {"«éclair»", "«éclair»"},
        {"ΐσως αύριο", "Ϊ́σως αύριο."},
        {"is it?", "Is it?"},
        {"hello world!", "Hello world!"},
        {"call me at 5", "Call me at 5."},
        {"one\r\ntwo   three\nfour five", "One two three four five."},
        {"éclair au chocolat", "Éclair au chocolat."},
        {"で す", "で す 。"},
        {"你好", "你好。"},
        {"ｶﾀｶﾅ", "ｶﾀｶﾅ。"},
        {"𠀋", "𠀋。"},
        {"नमस्ते", "नमस्ते।"},
        {"안녕하세요", "안녕하세요."},
        {"です。", "です。"},
        // Rust's is_alphanumeric: Arabic harakat are Alphabetic, the Devanagari virama is not.
        {"مرحباً", "مرحباً."},
        {"वाक्", "वाक्"},
    };
    for (const auto & c : cases) {
        require_prepared(config, c, "gradium_phonon", pocket_tts::PromptPunctuation::LetterOrDigit);
    }
}

// Rust's split_whitespace().join(" "): Unicode whitespace runs become one space, edges trimmed.
void test_phonon_prompt_whitespace() {
    const pocket_tts::PocketTTSModelConfig config;
    const Case cases[] = {
        {"  \thello  world \n", "Hello world."},
        {"one two　three", "One two three."},
        {" end? ", "End?"},
    };
    for (const auto & c : cases) {
        require_prepared(config, c, "gradium_phonon whitespace", pocket_tts::PromptPunctuation::LetterOrDigit);
    }
}

// Expected values follow xn-ptts space_chars (ptts/src/preprocess.rs), which the Japanese
// checkpoint was trained on: one space between characters, ASCII letter and digit runs and
// numbers kept whole, and a spaced "。" after a text that ends on a character.
void test_phonon_japanese_spacing() {
    pocket_tts::PocketTTSModelConfig config;
    config.space_characters = true;
    const Case cases[] = {
        {"こんにちは", "こ ん に ち は 。"},
        {"です。", "で す 。"},
        {"価格は1,234.5円でABC123です", "価 格 は 1,234.5 円 で ABC123 で す 。"},
        {"東京\u3000タワー", "東 京 タ ワ ー 。"},
        {"「はい」", "「 は い 」"},
        {"abc です", "Abc で す 。"},
        // Text the caller already spaced comes back unchanged.
        {"こ ん に ち は 。", "こ ん に ち は 。"},
    };
    for (const auto & c : cases) {
        require_prepared(config, c, "gradium_phonon japanese", pocket_tts::PromptPunctuation::LetterOrDigit);
    }
}

}  // namespace

int main() {
    try {
        test_greek_prompt_matches_reference();
        test_default_prompt_unchanged();
        test_phonon_prompt_matches_reference();
        test_phonon_prompt_whitespace();
        test_phonon_japanese_spacing();
        std::cout << "pocket_tts_text_prompt_test passed\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "pocket_tts_text_prompt_test failed: " << ex.what() << "\n";
        return 1;
    }
}
