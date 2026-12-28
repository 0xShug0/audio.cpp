// Pure-frontend component test for mesm-tts: sentence splitting, the espeak-ng
// to misaki-alphabet fold and the 510-codepoint chunking, checked against the
// reference semantics of Paradee tts.py and the misaki espeak fallback. The
// reference strings were produced with the same pipeline on the host; no
// espeak-ng installation or model checkpoint is needed to run this test.
#include "engine/community_models/mesm_tts/assets.h"
#include "engine/community_models/mesm_tts/frontend.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace engine::community_models::mesm_tts;

namespace {

void require(bool ok, const std::string & message) {
    if (!ok) throw std::runtime_error(message);
}

void check_sentences() {
    struct Case { std::string text; std::vector<std::string> expected; };
    const std::vector<Case> cases{
        {"The quick brown fox jumps over the lazy dog near the river bank.",
         {"The quick brown fox jumps over the lazy dog near the river bank."}},
        {"In 1990, the city spent $5 million on 21st-century, well-known projects.",
         {"In 1990, the city spent $5 million on 21st-century, well-known projects."}},
        {"Dr. Smith said: \"I can't go - it's 1,250 miles away.\"",
         {"Dr. Smith said: \"I can't go - it's 1,250 miles away.\""}},
        {"Hello.", {"Hello."}},
        {"J. R. R. Tolkien. Next.", {"J. R. R. Tolkien.", "Next."}},
        {"U.S. Army.  Next.", {"U.S. Army.", "Next."}},
        {"“Stop!” He paused.", {"“Stop!”", "He paused."}},
        {"First. Second! Third? Fourth… Fifth",
         {"First.", "Second!", "Third?", "Fourth…", "Fifth"}},
        {"line one\nline two\n\nline three", {"line one line two line three"}},
        {"No terminator at end", {"No terminator at end"}},
        {"end.", {"end."}},
        {"a.b c.d", {"a.b c.d"}},
        {u8"हिnder? no।danda split", {u8"हिnder? no।danda split"}},
        {"  leading and trailing   ", {"leading and trailing"}},
    };
    for (const auto & item : cases) {
        const auto actual = split_sentences(item.text);
        require(actual == item.expected, "split_sentences mismatch for: " + item.text);
    }
}

void check_fold() {
    struct Case { std::string raw; std::string folded; };
    const std::vector<Case> cases{
        {u8"ðə kwˈɪk bɹˈa^ʊn fˈɑːks d^ʒˈʌmps ˌo^ʊvɚ ðə lˈe^ɪzi dˈɑːɡ nˌɪ^ɹ ðə ɹˈɪvɚ bˈæŋk.",
         u8"ðə kwˈɪk bɹˈWn fˈɑks ʤˈʌmps ˌOvəɹ ðə lˈAzi dˈɑɡ nˌɪɹ ðə ɹˈɪvəɹ bˈæŋk."},
        {u8"ɪn nˈa^ɪntiːnhˈʌndɹɪd nˈa^ɪnti, ðə sˈɪɾi spˈɛnt dˈɑːlɚ fˈa^ɪv mˈɪli^ən ˌɔn twˈɛnti fˈɜːstsˈɛnt^ʃɚɹi, wˈɛlnˈo^ʊn pɹˈɑːd^ʒɛkts.",
         u8"ɪn nˈIntinhˈʌndɹɪd nˈInti, ðə sˈɪTi spˈɛnt dˈɑləɹ fˈIv mˈɪliən ˌɔn twˈɛnti fˈɜɹstsˈɛnʧəɹɹi, wˈɛlnˈOn pɹˈɑʤɛkts."},
        {u8"dˈɑːktɚ. smˈɪθ sˈɛd: \"a^ɪ kˈænt ɡˌo^ʊ ɪts wˈʌn,tˈuːhˈʌndɹɪd fˈɪfti mˈa^ɪlz ɐwˈe^ɪ.\"",
         u8"dˈɑktəɹ. smˈɪθ sˈɛd: \"I kˈænt ɡˌO ɪts wˈʌn,tˈuhˈʌndɹɪd fˈɪfti mˈIlz əwˈA.\""},
        {u8"həlˈo^ʊ.", u8"həlˈO."},
        // Edge symbols: flaps, schwa-r, length, affricates, palatals.
        {u8"ˈʌm", u8"ˈʌm"},
        {u8"ðə lˈɛɾɚ kjˈuː", u8"ðə lˈɛTəɹ kjˈu"},
        {u8"ʃˈiːp", u8"ʃˈip"},
        {u8"bˈɛɾɚ", u8"bˈɛTəɹ"},
        {u8"wˈɔːɾɚ", u8"wˈɔTəɹ"},
        {u8"ˈæktɚ", u8"ˈæktəɹ"},
        {u8"ˈɛkstɹə", u8"ˈɛkstɹə"},
        {u8"t^ʃˈɜːt^ʃ", u8"ʧˈɜɹʧ"},
    };
    for (const auto & item : cases) {
        const auto actual = fold_espeak_to_mesm(item.raw);
        require(actual == item.folded, "fold mismatch: got [" + actual + "] want [" + item.folded + "]");
    }
}

void check_chunks() {
    struct Case { std::string phonemes; std::vector<std::string> expected; };
    std::vector<Case> cases{
        {std::string(300, 'a') + ", " + std::string(150, 'b') + " " + std::string(100, 'c'),
         {std::string(300, 'a') + ",", std::string(150, 'b') + " " + std::string(100, 'c')}},
        {"hello world", {"hello world"}},
        {std::string(509, 'a'), {std::string(509, 'a')}},
        {std::string(510, 'a'), {std::string(510, 'a')}},
        {std::string(511, 'a'), {std::string(510, 'a'), "a"}},
        {std::string(300, 'x') + " " + std::string(300, 'y'),
         {std::string(300, 'x'), std::string(300, 'y')}},
        {" leading space", {" leading space"}},
    };
    {
        std::string words;
        for (int i = 0; i < 200; ++i) words += "word ";
        words.pop_back();
        const auto chunks = chunk_phonemes(words, 510);
        // Every chunk fits, and rejoining with single spaces recovers the input.
        require(chunks.size() >= 2, "word run should chunk");
        std::string rejoined;
        for (const auto & chunk : chunks) {
            require(chunk.size() <= 510, "chunk exceeds 510 codepoints");
            rejoined += chunk + " ";
        }
        rejoined.pop_back();
        require(rejoined == words, "chunked words do not rejoin");
    }
    {
        // A space at index 0 falls back to the hard cut (rfind == 0 -> max).
        const auto chunks = chunk_phonemes(" " + std::string(600, 'a'), 510);
        require(chunks.size() == 2, "leading-space chunk count");
        require(chunks[0] == std::string(509, 'a'), "leading-space first chunk");
        require(chunks[1] == std::string(91, 'a'), "leading-space second chunk");
    }
    {
        // A space exactly at the cut boundary is the break point.
        const auto chunks = chunk_phonemes(std::string(509, 'a') + " bbbbb", 510);
        require(chunks.size() == 2, "boundary chunk count");
        require(chunks[0] == std::string(509, 'a'), "boundary first chunk");
        require(chunks[1] == "bbbbb", "boundary second chunk");
    }
    for (const auto & item : cases) {
        const auto actual = chunk_phonemes(item.phonemes, 510);
        require(actual == item.expected, "chunk mismatch");
    }
}

void check_phoneme_ids() {
    ModelAssets assets;
    assets.max_ids = 512;
    assets.vocabulary = {{U'a', 1}, {U'b', 2}, {U' ', 3}};
    // Pads at both ends, out-of-vocabulary characters dropped.
    // 'c' is outside the toy vocabulary and drops out.
    require((phoneme_ids("ab ac", assets) == std::vector<int32_t>({0, 1, 2, 3, 1, 0})), "pad/drop semantics");
    // The filtered list caps at max_ids - 2 and the trailing pad survives.
    const auto capped = phoneme_ids(std::string(510, 'a'), assets);
    require(capped.size() == 512, "capped length");
    require(capped.front() == 0 && capped.back() == 0, "capped pads");
    require(capped[511] == 0, "trailing pad survives the cap");
    // A smaller window keeps the same shape.
    assets.max_ids = 10;
    const auto small = phoneme_ids(std::string(8, 'a'), assets);
    require(small.size() == 10 && small.front() == 0 && small.back() == 0, "small window");
    bool excessive = false;
    try {
        phoneme_ids(std::string(9, 'a'), assets);
    } catch (const std::length_error &) {
        excessive = true;
    }
    require(excessive, "overlong phoneme entries must not be truncated");
    // Nothing known throws.
    bool threw = false;
    try {
        phoneme_ids("xyz", assets);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    require(threw, "empty vocabulary match should throw");
    threw = false;
    try {
        phoneme_ids("  ", assets);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    require(threw, "whitespace alone must not synthesize");
}

}  // namespace

int main() {
    try {
        check_sentences();
        check_fold();
        check_chunks();
        check_phoneme_ids();
    } catch (const std::exception & error) {
        std::cerr << "mesm_tts frontend parity failed: " << error.what() << std::endl;
        return 1;
    }
    std::cout << "mesm_tts frontend parity: passed" << std::endl;
    return 0;
}