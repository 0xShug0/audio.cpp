#include "engine/community_models/pokka_tts/frontend.h"
#include "engine/community_models/pokka_tts/noise.h"
#include "engine/framework/io/json.h"
#include "engine/framework/text/codepoints.h"
#include "../unittests/test_assert.h"

#include <cmath>
#include <iostream>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using namespace engine::community_models::pokka_tts;
using engine::test::require;
using engine::test::require_close;
using engine::test::require_eq;

// The vectors of upstream's sampling.rs::matches_mlx_seed_470: the first six
// values of the first two 32-value frames.
void test_frame_noise_matches_upstream() {
    const float expected[2][6] = {
        {-0.09437954F, -0.65780336F, -1.5944144F, 1.3573525F, -1.7449994F, 0.5507706F},
        {0.01748154F, 1.5440935F, 0.6433053F, -1.4951944F, 0.5288848F, -0.70646244F},
    };
    FrameNoise noise(470);
    std::vector<float> frame(32);
    for (int f = 0; f < 2; ++f) {
        noise.fill(frame.data(), frame.size(), 1.0F);
        for (int i = 0; i < 6; ++i)
            require_close(frame[static_cast<size_t>(i)], expected[f][i], 2e-6F,
                          "seed 470 frame " + std::to_string(f) + " value " + std::to_string(i));
    }
    // Scaling only multiplies: the same key gives sqrt(temperature) times the unit draw.
    FrameNoise unit(7), scaled(7);
    std::vector<float> a(32), b(32);
    unit.fill(a.data(), a.size(), 1.0F);
    scaled.fill(b.data(), b.size(), 0.5F);
    for (size_t i = 0; i < a.size(); ++i) require_close(b[i], 0.5F * a[i], 1e-7F, "noise scale");
    // An odd width uses the right half of the last Threefry pair as 0.
    FrameNoise odd(470);
    std::vector<float> c(5);
    odd.fill(c.data(), c.size(), 1.0F);
    for (const float value : c) require(std::isfinite(value), "odd-width noise is finite");
}

std::vector<std::string> items(const std::string & text) {
    std::vector<std::string> out;
    for (const auto item : split_latin_items(text)) out.emplace_back(item);
    return out;
}

void test_latin_items() {
    require(items("The quick fox.") == std::vector<std::string>{"The", " ", "quick", " ", "fox", "."}, "plain words");
    require(items("don't re-enter") == std::vector<std::string>{"don't", " ", "re-enter"}, "apostrophe and hyphen join");
    require(items("end- start'") == std::vector<std::string>{"end", "- ", "start", "'"}, "dangling joiners split off");
    require(items("say [tomato](/təmˈAtO/) now") ==
            std::vector<std::string>{"say", " ", "[tomato](/təmˈAtO/)", " ", "now"}, "inline pronunciation");
    require(items("a <tag> b") == std::vector<std::string>{"a", " ", "<tag>", " ", "b"}, "angle tag");
    require(items("a < b") == std::vector<std::string>{"a", " ", "<", " ", "b"}, "lone angle bracket");
    require(items("[x] y") == std::vector<std::string>{"[", "x", "] ", "y"}, "bracket without pronunciation");
    require(items("café naïve") == std::vector<std::string>{"café", " ", "naïve"}, "Latin-1 letters");
    require(items("12, 3") == std::vector<std::string>{"12, 3"}, "digits and punctuation stay together");
}

// A tiny lexicon in upstream's JSON layout: IPA strings, POS-keyed heteronyms and phrases.
EnglishLexicon test_lexicon() {
    return EnglishLexicon::parse(engine::io::json::parse(R"({
        "hello": "həlˈO", "world": "wˈɜɹld", "cat": "kˈæt", "bus": "bˈʌs", "re": "ɹi", "enter": "ˈɛntəɹ",
        "read": {"VBD": "ɹˈɛd", "DEFAULT": "ɹˈid"}, "a lot of": "ə lˈɑt ʌv", "Paris": "pˈæɹɪs"
    })"));
}

EnglishPhones test_phones() {
    std::unordered_map<std::string, int32_t> tokens;
    int32_t id = 100;
    for (const char32_t c : std::u32string(U"həlˈOwɜɹdkætbʌsɪzimnɛtəpAOʌvɑ")) {
        tokens["<en:" + engine::text::utf32_to_utf8(std::u32string(1, c)) + ">"] = id++;
    }
    return EnglishPhones(tokens);
}

void test_lexicon_lookup() {
    const auto lexicon = test_lexicon();
    const auto word = [&](const char * text) { return lexicon.lookup(text).value_or("<none>"); };
    require_eq(word("hello"), std::string("həlˈO"), "exact entry");
    require_eq(word("Hello"), std::string("həlˈO"), "lowercase fallback");
    require_eq(word("Paris"), std::string("pˈæɹɪs"), "exact capitalized entry");
    require_eq(word("cat's"), std::string("kˈæts"), "possessive after a voiceless stop");
    require_eq(word("bus's"), std::string("bˈʌsɪz"), "possessive after a sibilant");
    require_eq(word("world's"), std::string("wˈɜɹldz"), "possessive after a voiced sound");
    require_eq(word("world'll"), std::string("wˈɜɹldl"), "'ll contraction");
    require_eq(word("re-enter"), std::string("ɹi ˈɛntəɹ"), "hyphenated compound");
    require(!lexicon.lookup("re-xyz"), "compound with an unknown part stays literal");
    require(!lexicon.lookup("read"), "heteronym stays literal without a POS tagger");
    require(!lexicon.lookup("xyz"), "unknown word");
    require(lexicon.phrases.count("a lot of") == 1, "phrase entry");
}

std::string describe(const std::vector<EnglishPiece> & pieces) {
    std::string out;
    for (const auto & piece : pieces) out += (piece.kind == EnglishPiece::Kind::Literal ? "L[" : "P[") + piece.text + "]";
    return out;
}

void test_resolution_and_phones() {
    const auto lexicon = test_lexicon();
    const auto phones = test_phones();
    require_eq(describe(resolve_english("say hello world.", lexicon, phones)),
               std::string("L[say ]P[həlˈO]L[ ]P[wˈɜɹld]L[.]"), "words");
    require_eq(describe(resolve_english("A lot of read", lexicon, phones)),
               std::string("P[ə lˈɑt ʌv]L[ read]"), "phrase, then heteronym");
    require_eq(describe(resolve_english("[tomato](/təmˈeɪtoʊ/) and [x](/ʘ/)", lexicon, phones)),
               std::string("P[təmˈAtO]L[ and x]"), "override, and one without tokens");
    require(phones.canonicalize("/ˈɛ.ɹoʊ/") == std::optional<std::string>("ˈɛɹO"), "override shorthand");
    require(!phones.canonicalize("/ʘ/"), "unknown symbol");
    const std::vector<int32_t> space{7};
    const auto ids = phones.ids("ə lˈɑt", space);
    require_eq(ids.size(), size_t{6}, "phoneme ids with a word gap");
    require_eq(ids[1], 7, "space ids between words");
}

}  // namespace

int main() {
    try {
        test_frame_noise_matches_upstream();
        test_latin_items();
        test_lexicon_lookup();
        test_resolution_and_phones();
        std::cout << "pokka_tts frame noise, text items and lexicon: passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
