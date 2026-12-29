// Manual model-frontend A/B probe. Prints complete results before timing the
// production operation; baseline and candidate use the identical input corpus.
#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/json.h"
#include "engine/framework/text/codepoints.h"
#include "../unittests/test_assert.h"

#if defined(TEXT_CODEPOINT_MODEL_SOPRO_TTS)
#include "engine/community_models/sopro_tts/text_tokenizer.h"
#elif defined(TEXT_CODEPOINT_MODEL_INFLECT_V2)
#include "engine/community_models/inflect_v2/frontend.h"
#elif defined(TEXT_CODEPOINT_MODEL_VIENEU_V3_TURBO)
#include "engine/community_models/vieneu_v3_turbo/frame_cap.h"
#elif defined(TEXT_CODEPOINT_MODEL_REVERB)
#include "engine/community_models/reverb/frontend.h"
#elif defined(TEXT_CODEPOINT_MODEL_ZONOS3)
#include "engine/community_models/zonos3/shared/textnorm.h"
#include "engine/community_models/zonos3/shared/tokenizer.h"
#elif defined(TEXT_CODEPOINT_MODEL_F5_TTS)
#include "engine/community_models/f5_tts/synthesize.h"
#elif defined(TEXT_CODEPOINT_MODEL_SANOTTS)
#include "../../src/community_models/sanotts/frontend.cpp"
#elif defined(TEXT_CODEPOINT_MODEL_KITTEN_TTS)
#include "../../src/community_models/kitten_tts/frontend.cpp"
#elif defined(TEXT_CODEPOINT_MODEL_FISH_DRAMA3)
#include "../../src/community_models/fish_drama3/prompt.cpp"
#elif defined(TEXT_CODEPOINT_MODEL_SOPRANO_TTS)
#include "../../src/community_models/soprano_tts/text_normalizer.cpp"
#elif defined(TEXT_CODEPOINT_MODEL_KOKORO)
#include "../../src/models/kokoro_tts/frontend.cpp"
#elif defined(TEXT_CODEPOINT_MODEL_OMNIVOICE)
#include "engine/models/omnivoice/prompt_builder.h"
#elif defined(TEXT_CODEPOINT_MODEL_SUPERTONIC)
#include "engine/models/supertonic/tokenizer_text.h"
#elif defined(TEXT_CODEPOINT_MODEL_KALE)
#include "engine/community_models/kale_tts/frontend.h"
#elif defined(TEXT_CODEPOINT_MODEL_PIPER)
#include "engine/community_models/piper_tts/assets.h"
#include "engine/community_models/piper_tts/frontend.h"
#endif

#include <chrono>
#include <iostream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

#ifndef TEXT_CODEPOINT_BASELINE
void check_shared_operations() {
    namespace text = engine::text;
    using engine::test::require;
    const std::string input = std::string("A\0", 2) + "𠀀e\u0301";
    const std::u32string scalars{U'A', U'\0', U'𠀀', U'e', U'\u0301'};
    require(text::utf8_to_utf32(input) == scalars && text::utf32_to_utf8(scalars) == input,
        "UTF-32 conversion preserves scalar order and original UTF-8 bytes");
    const std::vector<uint32_t> values(scalars.begin(), scalars.end());
    require(text::decode_codepoints(input) == values && text::encode_codepoints(values) == input,
        "numeric-vector conversion agrees with UTF-32 conversion");
    for (const auto cp : {uint32_t{0xD800}, uint32_t{0xDFFF}, uint32_t{0x110000}, uint32_t{0xFFFFFFFF}}) {
        bool rejected = false;
        try { (void)text::encode_codepoints({cp}); }
        catch (const std::invalid_argument &) { rejected = true; }
        require(rejected, "encoding rejects surrogate and out-of-range scalars");
    }
}
#endif

[[maybe_unused]] void print(const std::string & value) { std::cout << engine::io::json::stringify_string(value); }
template<typename T> void print(const T & value) { std::cout << value; }
template<typename T> void print(const std::vector<T> & values) {
    std::cout << '[';
    for (size_t i = 0; i < values.size(); ++i) { if (i) std::cout << ','; print(values[i]); }
    std::cout << ']';
}
[[maybe_unused]] size_t result_size(const std::string & value) { return value.size(); }
template<typename T> size_t result_size(const std::vector<T> & value) { return value.size(); }
template<typename T> size_t result_size(const T &) { return 1; }

std::vector<std::string> corpus() {
    const std::string sentence = "The morning light filled the room. We prepared for a walk through the park, beside the river. ";
    std::string long_text;
    for (int i = 0; i < 64; ++i) long_text += sentence;
    return {sentence, "état, Straße, mañana. café e\u0301", "こんにちは。今天一起散步！", "𠀀 😀 ｶﾅ カナ かな",
        "[laugh] <en>Hello</en> <|emotion_1|> (quietly) world!", long_text};
}

template<typename Function>
void check(const char * label, const std::vector<std::string> & inputs, Function function, int repeats) {
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto result = function(inputs[i]);
        std::cout << label << " case=" << i << " result=";
        print(result);
        std::cout << '\n';
    }
    volatile size_t retained = 0;
    for (const auto index : {size_t{0}, inputs.size() - 1}) {
        const auto started = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i) retained += result_size(function(inputs[index]));
        const auto elapsed = engine::debug::elapsed_ms(started);
        engine::debug::timing_log_scalar(std::string("text.codepoints.") + label +
            (index ? ".long.ms_per_call" : ".short.ms_per_call"), elapsed / repeats);
    }
    if (retained == 0) throw std::runtime_error("frontend probe produced no results");
}

} // namespace

int main(int argc, char ** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) != "--log" || argc > 4)
            throw std::invalid_argument("usage: codepoint_frontend_probe --log [repeats] [model.gguf]");
        const int repeats = argc >= 3 ? std::stoi(argv[2]) : 100;
        if (repeats <= 0) throw std::invalid_argument("repeats must be positive");
        engine::debug::configure_logging({true, std::nullopt});
        const auto started = std::chrono::steady_clock::now();
#ifndef TEXT_CODEPOINT_BASELINE
        check_shared_operations();
#endif
        std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
        const auto inputs = corpus();
#if defined(TEXT_CODEPOINT_MODEL_SOPRO_TTS)
        namespace model = engine::community_models::sopro_tts;
        engine::test::require(model::normalize_text("  <|lang_de|>\u00a0<|voice|>ß ist…") ==
            "<|lang_de|> <|voice|> SS ist...", "Sopro preserves tags and capitalizes the spoken body");
        engine::test::require(model::normalize_text("  élève\u202f!  ") == "Élève!", "Sopro French spacing");
        check("sopro_normalize", inputs, model::normalize_text, repeats);
        check("sopro_chunks", inputs, [](const auto & text) { return model::split_text(text, 160); }, repeats);
#elif defined(TEXT_CODEPOINT_MODEL_INFLECT_V2)
        using Frontend = engine::models::inflect_v2::InflectV2Frontend;
        check("inflect_chunks", inputs, [](const auto & text) { return Frontend::split_text(text, 160); }, repeats);
        check("inflect_ipa", {"həlˈəʊ wˈɜːld", "kɹiːˈeɪt ðə nˈɛkst θˈɪŋ"}, Frontend::tokens_from_phonemes, repeats);
#elif defined(TEXT_CODEPOINT_MODEL_VIENEU_V3_TURBO)
        check("vieneu_caps", inputs, [](const auto & text) {
            return std::vector<int64_t>{engine::models::vieneu_v3_turbo::syllable_count(text),
                engine::models::vieneu_v3_turbo::max_expected_frames(text)};
        }, repeats);
#elif defined(TEXT_CODEPOINT_MODEL_REVERB)
        check("reverb_prepare", inputs, engine::community_models::reverb::prepare_text, repeats);
        check("reverb_chunks", inputs, [](const auto & text) {
            return engine::community_models::reverb::split_text(text, "The morning light filled the room.", 100);
        }, repeats);
        check("reverb_duration", inputs, [](const auto & text) {
            return engine::community_models::reverb::estimate_frames(text, "The morning light filled the room.", 100);
        }, repeats);
#elif defined(TEXT_CODEPOINT_MODEL_ZONOS3)
        check("zonos_lines", inputs, engine::models::zonos3::zonos3_collapse_line_breaks, repeats);
        check("zonos_whitespace", std::vector<std::string>{"Hello\t\nworld", "A\u0085B\u2028C\u00A0D", "こんにちは\n世界！"},
            engine::models::zonos3::zonos3_collapse_line_breaks, repeats);
        check("zonos_pieces", inputs, engine::models::zonos3::Zonos3Tokenizer::split, repeats);
#elif defined(TEXT_CODEPOINT_MODEL_F5_TTS)
        if (argc != 4) throw std::invalid_argument("F5 probe requires path beside vocab.txt");
        check("f5_ids", std::vector<std::string>{
            "صباح الخير، خرجنا للمشي بالقرب من النهر.", "مَرْحَبًا بِكُمْ، هٰذَا اخْتِبَارٌ.",
            "Hello café e\u0301 😀 𠀀", "السَّلَامُ عَلَيْكُمْ! ١٢٣٤٥. مرحباً بكم.", inputs.back()},
            [&](const auto & text) {
                return engine::models::f5_tts::f5_test_token_ids(argv[3], "MSA", "نص مرجعي.", text);
            }, repeats);
#elif defined(TEXT_CODEPOINT_MODEL_SANOTTS)
        check("sano_chunks", inputs, [](const auto & text) {
            return engine::models::sanotts::SanoTtsFrontend::split_text(text, 160);
        }, repeats);
        engine::test::require(engine::models::sanotts::apply_e2m("n̩ ɹ̩") == "ᵊn ᵊɹ",
            "Syllabic markers precede the entire consonant");
        check("sano_ipa", {"həlˈəʊ", "n̩", "ɹ̩", "a͡ɪ"}, engine::models::sanotts::apply_e2m, repeats);
#elif defined(TEXT_CODEPOINT_MODEL_KITTEN_TTS)
        check("kitten_join", inputs, engine::models::kitten_tts::basic_english_tokenize_join, repeats);
#elif defined(TEXT_CODEPOINT_MODEL_FISH_DRAMA3)
        check("drama_tag", {inputs[0], "　<|speaker:1|> Hello", "  <|speaker:2|> 𠀀", inputs.back()},
            [](const auto & text) { return engine::models::fish_drama3::tagged(text, true); }, repeats);
#elif defined(TEXT_CODEPOINT_MODEL_SOPRANO_TTS)
        check("soprano_ascii", inputs, engine::community_models::soprano_tts::convert_to_ascii, repeats);
#elif defined(TEXT_CODEPOINT_MODEL_KOKORO)
        if (argc != 4) throw std::invalid_argument("Kokoro probe requires model.gguf");
        namespace model = engine::models::kokoro_tts;
        const auto assets = model::load_kokoro_assets(argv[3]);
        const auto language_cases = engine::io::json::parse_file(ENGINE_KOKORO_CASES);
        std::vector<std::pair<std::string, std::string>> languages;
        for (const auto & item : language_cases.as_array()) {
            languages.emplace_back(item.require("language").as_string(), item.require("text").as_string());
        }
        languages.insert(languages.end(), {{"a", "She said, “Hello!” Dr. Smith paid $25.50 and left."},
            {"b", "The square near the river is quiet. We enjoyed our walk."},
            {"j", "私は２５歳です。学校には１００人の学生がいます。"},
            {"z", "我今年２５岁，买了１２个苹果。"}});
        for (size_t i = 0; i < languages.size(); ++i) {
            check(("kokoro_g2p_" + std::to_string(i)).c_str(), {languages[i].second}, [&](const auto & text) {
                return assets->multilingual_g2p->phonemize(text, languages[i].first);
            }, repeats);
        }
        const auto english = assets->multilingual_g2p->phonemize(inputs.front(), "a");
        std::cout << "kokoro_english_g2p case=0 result=";
        print(english);
        std::cout << '\n';
        std::string long_phonemes;
        for (int i = 0; i < 32; ++i) long_phonemes += english + " ";
        check("kokoro_encode", {english, "həlˈO wɜɹld", "é 𠀀 😀", std::string("A\0", 2), long_phonemes}, [&](const auto & phonemes) {
            const auto result = model::encode_input_ids_and_count(phonemes, *assets, false);
            std::vector<int64_t> out{static_cast<int64_t>(result.phoneme_count)};
            out.insert(out.end(), result.ids.begin(), result.ids.end());
            return out;
        }, repeats);
        const auto strict = model::encode_input_ids_and_count(english, *assets, true);
        const auto generated = model::encode_input_ids_and_count(english, *assets, false);
        engine::test::require(strict.ids == generated.ids && strict.phoneme_count == generated.phoneme_count,
            "Valid supplied phonemes and generated phonemes use identical symbol mapping");
        bool unknown_rejected = false;
        try { (void)model::encode_input_ids_and_count("😀", *assets, true); }
        catch (const std::runtime_error & error) {
            unknown_rejected = std::string(error.what()).find("vocab is missing phoneme symbol") != std::string::npos;
        }
        engine::test::require(unknown_rejected, "Unsupported supplied phonemes retain their explicit error");
        for (const auto & invalid : {std::string("a\x80"), std::string("\xC0\xAF"),
                 std::string("\xED\xA0\x80"), std::string("\xF4\x90\x80\x80")}) {
            for (bool supplied : {false, true}) {
                bool rejected = false;
                try { (void)model::encode_input_ids_and_count(invalid, *assets, supplied); }
                catch (const std::invalid_argument &) { rejected = true; }
                engine::test::require(rejected, "Both phoneme paths explicitly reject malformed scalar encodings");
            }
        }

#elif defined(TEXT_CODEPOINT_MODEL_OMNIVOICE)
        if (argc != 4) throw std::invalid_argument("OmniVoice probe requires model.gguf");
        namespace model = engine::models::omnivoice;
        const auto assets = model::load_omnivoice_assets(argv[3]);
        const model::OmniVoiceTextTokenizer tokenizer(assets);
        const model::OmniVoicePromptBuilder builder(assets, tokenizer);
        auto omni_inputs = inputs;
        omni_inputs.insert(omni_inputs.end() - 1, {"Dr. Smith said, ‘Hello!’ 今天 一起 散步。", "中 A 文  B C", "中  文", "𠀀 A 中", "a\t中\nb", std::string("A\0中", 5)});
        check("omnivoice_chunks", omni_inputs, [&](const auto & text) {
            return builder.chunk_text_punctuation(text, 160);
        }, repeats);
        check("omnivoice_duration", inputs, [&](const auto & text) {
            return builder.estimate_target_tokens(text, std::nullopt, std::nullopt, 1.0f);
        }, repeats);
        check("omnivoice_prompt_ids", omni_inputs, [&](const auto & text) {
            model::OmniVoiceRequest request;
            request.text = text;
            request.reference_text = "参考 录音";
            return builder.build(request).text_token_ids;
        }, repeats);
        for (int mode = 0; mode < 3; ++mode) {
            model::OmniVoiceRequest request;
            request.text = mode == 2 ? "Hello, a quiet morning" : "今天 一起 散步。Hello 世界";
            if (mode == 1) {
                model::OmniVoiceAudioTokens reference;
                reference.frames = 25;
                reference.codebooks = assets->config.num_audio_codebook;
                reference.token_ids.assign(reference.frames * reference.codebooks, 1);
                request.reference_audio_tokens = std::move(reference);
                request.reference_text = "参考 录音";
            } else if (mode == 2) request.instruct = "female, young adult, moderate pitch";
            const auto prompt = builder.build(request);
            std::cout << "omnivoice_prompt case=" << mode << " result=";
            print(prompt.text_token_ids);
            std::cout << " style="; print(prompt.style_token_ids);
            std::cout << " reference="; print(prompt.reference_text);
            std::cout << " target=" << prompt.target_audio_tokens << '\n';
        }
#elif defined(TEXT_CODEPOINT_MODEL_SUPERTONIC)
        if (argc != 4) throw std::invalid_argument("Supertonic probe requires model.gguf");
        namespace model = engine::models::supertonic;
        const model::SupertonicTextTokenizer tokenizer(model::load_supertonic_assets(argv[3]));
        check("supertonic_ids", std::vector<std::string>{inputs[0], inputs[1], inputs[2], "😀 カナ かな", inputs[4], inputs[5]}, [&](const auto & text) { return tokenizer.encode(text, "en").ids; }, repeats);
#elif defined(TEXT_CODEPOINT_MODEL_KALE)
        if (argc != 4) throw std::invalid_argument("Kale probe requires model.gguf");
        namespace model = engine::models::kale_tts;
        const auto assets = model::load_kale_assets(argv[3]);
        const model::KaleFrontend frontend(*assets, {}, {});
        using namespace engine::text;
        const PronunciationLexicon words({LexiconFormat::IpaTsv, LexiconConfig::Inflection::PossessiveBySound,
            LexiconConfig::Keys::AsciiLower}, {"AI\tˌeɪˈaɪ\nai\tˈaɪ\ncat\tkæt\n", "cat\tkˈæt\n"});
        const auto spans = words.resolve("AI ai cat's");
        engine::test::require(spans.at(0).value == "ˌeɪˈaɪ" && spans.at(1).value == "ˈaɪ" &&
            spans.at(2).value == "kˈæts", "Kale exact spelling and overrides before inflection");
        for (const auto * accent : {"en-us", "en-gb"}) {
            engine::test::require(frontend.sentences(u8"🎵 🎵", accent).empty(),
                "Kale skips emoji-only sentences");
            const auto first_ids = [&](const std::string & input) {
                return frontend.sentences(input, accent).at(0).word_ids.at(0);
            };
            engine::test::require(first_ids("The hour") == frontend.phoneme_ids("ðɪ") &&
                first_ids("the apple") == frontend.phoneme_ids("ðɪ") &&
                first_ids("the university") == frontend.phoneme_ids("ðə") &&
                first_ids("the car") == frontend.phoneme_ids("ðə"), "Kale selects #v by sound, including silent h");
            engine::test::require(first_ids("the, apple") == frontend.phoneme_ids("ðə,"),
                "Kale lookahead stops at punctuation");
            engine::test::require(first_ids("GPS") != first_ids("gps"), "Kale distinguishes uppercase dictionary entries");
            const auto compound = frontend.sentences("hello-world", accent);
            const auto separate = frontend.sentences("hello world", accent);
            engine::test::require(compound.size() == 1 && separate.size() == 1 &&
                compound.front().ids == separate.front().ids, "known compound uses both dictionary readings");
            const auto number = frontend.sentences(u8"12!€", accent);
            const auto twelve = frontend.sentences("12!", accent);
            engine::test::require(number.size() == 1 && twelve.size() == 1 && number[0].ids == twelve[0].ids,
                "Kale keeps the exclamation after twelve without splitting the euro sign");
            const auto dog = frontend.sentences(u8"The dog\u2019s ball.", accent);
            const auto plain = frontend.sentences("The dog's ball.", accent);
            engine::test::require(dog.size() == 1 && plain.size() == 1 && dog.front().ids == plain.front().ids,
                "Curly possessives use the same pronunciation as ASCII possessives");
            for (const auto * input : {u8"Hello\u00a0world.", u8"Hello\u3000world.", u8"Hello\ufeffworld.", u8"Hello🎵world.", u8"Hello 🎵 world.", u8"Hello € world."}) {
                const auto sentences = frontend.sentences(input, accent);
                engine::test::require(sentences.size() == 1 && sentences.front().text == "Hello world." &&
                    sentences.front().word_ids.size() == 2, "Unicode spaces separate two spoken words");
                if (const auto * ettin = frontend.ettin()) {
                    const auto e = model::ettin_inputs(*ettin, sentences.front().text, "");
                    engine::test::require(e.words == 2, "Ettin sees two words");
                }
            }
        }
        check("kale_ids", std::vector<std::string>{"həlˈəʊ wˈɜːld", "kɹiːˈeɪt ðə nˈɛkst θˈɪŋ"},
            [&](const auto & text) { return frontend.phoneme_ids(text); }, repeats);
        if (const auto * ettin = frontend.ettin()) {
            check("kale_ettin", inputs, [&](const auto & text) {
                const auto encoded = ettin->encode(text);
                std::vector<int64_t> result(encoded.ids.begin(), encoded.ids.end());
                for (const auto & offset : encoded.offsets) {
                    result.insert(result.end(), {offset.first, offset.second});
                }
                return result;
            }, repeats);
            check("kale_wavg", inputs, [&](const auto & text) {
                return model::ettin_inputs(*ettin, text, "The previous sentence.").wavg;
            }, repeats);
        }
#elif defined(TEXT_CODEPOINT_MODEL_PIPER)
        if (argc != 4) throw std::invalid_argument("Piper probe requires model.gguf");
        namespace model = engine::models::piper_tts;
        const auto assets = model::load_piper_tts_assets(argv[3]);
        const model::PiperTtsFrontend frontend({}, {}, assets->config.espeak_voice,
            assets->config.phoneme_id_map, 100000);
        check("piper_ids", std::vector<std::string>{inputs.front(), "Café, mañana! A quiet voice; three birds.", inputs.back()},
            [&](const auto & text) { return frontend.encode(text).token_ids; }, repeats);
#endif
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
        return 0;
    } catch (const std::exception & error) { std::cerr << error.what() << '\n'; return 1; }
}
