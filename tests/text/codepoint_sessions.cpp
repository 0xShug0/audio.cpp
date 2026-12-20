// Manual A/B checks of the actual private frontend functions. Follow the
// component-test convention: include the implementation, add no production hook.
#if defined(TEXT_CODEPOINT_SESSION_FIRERED)
#include "../../src/models/fireredtts3/session.cpp"
#elif defined(TEXT_CODEPOINT_SESSION_POCKET)
#include "../../src/models/pocket_tts_small/conditioning.cpp"
#include "engine/models/pocket_tts/text_conditioner.h"
#include "engine/models/pocket_tts/assets.h"
#include "engine/models/pocket_tts/routing.h"
#elif defined(TEXT_CODEPOINT_SESSION_MIO)
#include "../../src/models/miotts/session.cpp"
#elif defined(TEXT_CODEPOINT_SESSION_MING)
#include "../../src/models/ming3_tts/session.cpp"

#endif

#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/json.h"
#include "engine/framework/text/codepoints.h"
#include "../unittests/test_assert.h"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>

namespace {
[[maybe_unused]] void print(const std::u32string & value) {
    std::cout << '[';
    for (size_t i = 0; i < value.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << static_cast<uint32_t>(value[i]);
    }
    std::cout << ']';
}
[[maybe_unused]] size_t size(const std::u32string & value) { return value.size(); }
void print(const std::string & value) { std::cout << engine::io::json::stringify_string(value); }
template<typename T> void print(const T & value) { std::cout << value; }
template<typename T> void print(const std::vector<T> & values) {
    std::cout << '[';
    for (size_t i = 0; i < values.size(); ++i) { if (i) std::cout << ','; print(values[i]); }
    std::cout << ']';
}
size_t size(const std::string & value) { return value.size(); }
template<typename T> size_t size(const std::vector<T> & value) { return value.size(); }
template<typename T> size_t size(const T & value) { return static_cast<size_t>(value); }

template<typename Function>
void check(const char * label, const std::vector<std::string> & cases, Function function, int repeats = 100) {
    for (size_t i = 0; i < cases.size(); ++i) {
        std::cout << label << " case=" << i << " result=";
        print(function(cases[i]));
        std::cout << '\n';
    }
    volatile size_t retained = 0;
    for (const auto index : {size_t{0}, cases.size() - 1}) {
        const std::string * volatile input = &cases[index];
        Function * volatile callable = &function;
        const auto start = std::chrono::steady_clock::now();
        const std::string unicode = std::string("A\0", 2) + "é𠀀";
        const std::vector<std::vector<engine::text::CodepointRange>> groups{
            {{'A', 'Z'}, {'A', 'A'}}, {{0x20000, 0x2FA1F}}, {}, {{0, 0}}};
        engine::test::require(engine::text::count_codepoints(unicode, groups) ==
            engine::text::count_codepoints(engine::text::utf8_to_utf32(unicode), groups),
            "UTF-8 and decoded range counts agree, including NUL and supplementary characters");
        for (int i = 0; i < repeats; ++i) retained += size((*callable)(*input));
        engine::debug::timing_log_scalar(std::string("text.codepoints.") + label +
            (index ? ".long.ms_per_call" : ".short.ms_per_call"), engine::debug::elapsed_ms(start) / repeats);
    }
    (void)retained;
}
}

int main(int argc, char ** argv) {
    try {
        if (argc != 2 || std::string(argv[1]) != "--log")
            throw std::invalid_argument("usage: codepoint_session_probe --log");
        engine::debug::configure_logging({true, std::nullopt});
        const auto start = std::chrono::steady_clock::now();
        std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
        std::string long_text;
        for (int i = 0; i < 16; ++i) long_text += "The morning light. 今朝の光。 مرحباً بكم. café e\u0301 😀 ";
        const std::vector<std::string> cases{
            "The morning light filled the room.", "a漢", "ab漢", "漢漢a", "𠀀😀é", "\t\n\r ",
            "漢字abcdefgh", "漢abcdefghi", "㐀かなカナ豈", std::string("A\0漢", 5), long_text};
#if defined(TEXT_CODEPOINT_SESSION_FIRERED)
        namespace model = engine::models::fireredtts3;
        engine::runtime::TaskRequest request;
        request.text_input = engine::runtime::Transcript{};
        check("firered_chunk_budget", cases, [&](const auto & input) {
            request.text_input->text = input;
            return model::default_text_chunk_size(request);
        });
        for (size_t i = 0; i < cases.size(); ++i) {
            request.text_input->text = cases[i];
            std::vector<std::string> chunks;
            for (const auto & chunk : model::split_request(request)) chunks.push_back(chunk.text_input->text);
            std::cout << "firered_chunks case=" << i << " result=";
            print(chunks);
            std::cout << '\n';
        }
        request.text_input->text = "漢字";
        request.audio_input = engine::runtime::AudioBuffer{};
        engine::test::require(model::default_text_chunk_size(request) == 600,
            "Editing keeps its existing whole-recording budget");
        request.audio_input.reset();
        for (const auto & invalid : {std::string("\x80"), std::string("\xC0\xAF"),
                 std::string("\xED\xA0\x80"), std::string("\xF4\x90\x80\x80")}) {
            request.text_input->text = invalid;
            bool rejected = false;
            try { (void)model::default_text_chunk_size(request); }
            catch (const engine::runtime::InvalidRequestError &) { rejected = true; }
            engine::test::require(rejected, "Malformed FireRedTTS3 text is an explicit client error");
        }
        request.text_input.reset();
        engine::test::require(model::default_text_chunk_size(request) == 600,
            "Missing text keeps the existing default budget");
#elif defined(TEXT_CODEPOINT_SESSION_POCKET)
        namespace pocket = engine::models::pocket_tts;
        namespace small = engine::models::pocket_tts_small;
        using pocket::prompt_text::replacement;
        auto prompts = cases;
        prompts.erase(prompts.begin() + 5);
        prompts.insert(prompts.end() - 1, {"état réglé", "«hello," " she said»", "ΐσως αύριο", "ΰστερα", "hello -- )", R"(hello,")", "hello...", "\t  hello !\n", "Dr. Miller paid $822.95, then left. Visit www.kyutai.org.", "Hello. 42 people came.", "Καλημέρα;"});
        const std::vector<engine::text::CodepointReplacement> replacements{
            replacement("«", ""), replacement("»", ""), replacement("\"", ""), replacement("é", "ee"), replacement("x", "é")};
        for (int mode = 0; mode < 5; ++mode) {
            pocket::PocketTTSModelConfig config;
            config.capitalize_first_letter = mode != 2;
            config.append_terminal_punctuation = mode != 3;
            if (mode == 4) {
                config.replace_characters = replacements;
                config.pad_with_spaces_for_short_inputs = true;
                config.remove_semicolons = true;
            }
            check(("pocket_prepare_" + std::to_string(mode)).c_str(), prompts, [&](const auto & text) {
                return pocket::prepare_prompt_text(config, text,
                    mode == 1 ? pocket::PromptPunctuation::LetterOrDigit : pocket::PromptPunctuation::PocketTTS);
            }, 20);
        }
        for (bool replace : {false, true}) {
            check(replace ? "small_prepare_replace" : "small_prepare", prompts, [&](const auto & text) {
                return small::prepare_pocket_tts_small_text(text, replace, replace,
                    replace ? replacements : std::vector<engine::text::CodepointReplacement>{});
            }, 20);
        }
        engine::test::require(small::prepare_pocket_tts_small_text("«привет», she said.", false, false, {}) ==
            "«привет», she said.", "Small preserves a lowercase Cyrillic initial after a quote");
        engine::test::require(small::prepare_pocket_tts_small_text("ß ist ein Buchstabe.", false, false, {}) ==
            "ß ist ein Buchstabe.", "Small keeps sharp s as one letter");
        pocket::PocketTTSModelConfig chain_config;
        chain_config.replace_characters = {replacement("x", "é"), replacement("é", "e")};
        engine::test::require(pocket::prepare_prompt_text(chain_config, "x", pocket::PromptPunctuation::PocketTTS) == "É.",
            "PocketTTS translates each original character only once");
        engine::test::require(small::prepare_pocket_tts_small_text("x", false, false, chain_config.replace_characters) == "É.",
            "PocketTTS Small translates each original character only once");
        const std::vector<engine::text::CodepointReplacement> english_small{
            replacement("–", ","), replacement("—", ","), replacement("’", "'"), replacement("‘", "'")};
        engine::test::require(small::prepare_pocket_tts_small_text(
            "“it’s ready” — go!", false, false, english_small) == "“It's ready” , go!",
            "Small capitalizes past opening quotes and applies its own English dash mappings");
        for (const auto & invalid : {std::string("x\x80"), std::string("\xC0\xAF"),
                 std::string("\xED\xA0\x80"), std::string("\xF4\x90\x80\x80")}) {
            for (bool use_small : {false, true}) {
                bool rejected = false;
                try {
                    if (use_small) (void)small::prepare_pocket_tts_small_text(invalid, false, false, {});
                    else (void)pocket::prepare_prompt_text({}, invalid, pocket::PromptPunctuation::PocketTTS);
                } catch (const std::invalid_argument &) { rejected = true; }
                engine::test::require(rejected, "Both frontends explicitly reject malformed Unicode scalars");
            }
        }
        bool empty_key_rejected = false;
        try { (void)small::prepare_pocket_tts_small_text("x", false, false, {replacement("", "y")}); }
        catch (const std::invalid_argument &) { empty_key_rejected = true; }
        engine::test::require(empty_key_rejected, "Empty replacement keys fail explicitly instead of looping forever");
        pocket::PocketTTSAssets assets;
        small::Assets small_assets;
        assets.tokenizer_pieces = engine::tokenizers::load_sentencepiece_model(
            std::filesystem::path(ENGINE_TEST_ASSET_ROOT) / "tokenizers" / "tokenizer-1.model");
        small_assets.tokenizer_pieces = assets.tokenizer_pieces;
        for (int budget : {8, 50}) {
            check(("pocket_chunks_" + std::to_string(budget)).c_str(), prompts, [&](const auto & text) {
                return pocket::TextConditioner().split_into_sentence_chunks(assets, text, budget);
            }, 20);
            check(("small_chunks_" + std::to_string(budget)).c_str(), prompts, [&](const auto & text) {
                return small::TextConditioner().split_into_sentence_chunks(small_assets, text, budget);
            }, 20);
        }
#elif defined(TEXT_CODEPOINT_SESSION_MIO)
        namespace model = engine::models::miotts;
        check("mio_chunk_budget", cases, model::default_text_chunk_size);
        check("mio_language", cases, model::detect_best_of_n_language);
        check("mio_cer", cases, model::normalize_for_cer);
        using engine::text::CodepointRange;
        using engine::text::filter_codepoints;
        engine::test::require(filter_codepoints((std::string("A\0", 2) + "é𠀀é"),
            {{'A', 'Z'}, {'A', 'A'}, {0, 0}, {0x20000, 0x2FA1F}, {0x300, 0x36F}}) ==
            std::u32string{U'A', U'\0', U'𠀀', U'́'},
            "Range filtering preserves order, NUL, supplementary and combining characters without duplicate matches");
        engine::test::require(filter_codepoints("abc", {}).empty(), "Empty ranges select nothing");
        for (const auto & invalid : {std::string("a\x80"), std::string("\xC0\xAF"),
                 std::string("\xED\xA0\x80"), std::string("\xF4\x90\x80\x80")}) {
            bool rejected = false;
            try { (void)filter_codepoints(invalid, {}); }
            catch (const std::invalid_argument &) { rejected = true; }
            engine::test::require(rejected, "Range filtering validates excluded input too");
        }
        engine::test::require(model::approximate_phoneme_count("A1 é漢😀", "en") == 2,
            "English approximate phonemes retain ASCII letter and digit policy");
        engine::test::require(model::approximate_phoneme_count("漢😀", "ja") == 2,
            "Japanese approximate phonemes count Unicode scalars");
        engine::test::require(model::asr_error("かなABC", "かなabc", "ja") == 0.0,
            "CER keeps ASCII lowercase behavior");
        engine::test::require(model::asr_error("かな", "か", "ja") == 0.5,
            "CER edit distance accepts the final filtered sequence directly");

#elif defined(TEXT_CODEPOINT_SESSION_MING)
        check("ming_chunk_budget", cases, engine::models::ming3_tts::default_text_chunk_size);
        for (const auto & invalid : {std::string("\x80"), std::string("\xC0\xAF"),
                 std::string("\xED\xA0\x80"), std::string("\xF4\x90\x80\x80")}) {
            bool rejected = false;
            try { (void)engine::models::ming3_tts::default_text_chunk_size(invalid); }
            catch (const engine::runtime::InvalidRequestError &) { rejected = true; }
            engine::test::require(rejected, "Malformed Ming text is a client error");
        }

#endif
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(start));
        return 0;
    } catch (const std::exception & error) { std::cerr << error.what() << '\n'; return 1; }
}
