#include "engine/community_models/confucius4_r2t2/text_postprocess.h"
#include "engine/models/canary_asr/language.h"
#include "engine/community_models/piper_tts/language.h"
#include "engine/community_models/vieneu_v3_turbo/assets.h"
#include "engine/models/qwen3_tts/assets.h"
#include "engine/models/qwen3_tts/conditioning.h"
#include "engine/models/qwen3_asr/languages.h"
#include "engine/community_models/kitten_tts/frontend.h"
#include "engine/community_models/mms_forced_aligner/text_processor.h"
#include "engine/framework/debug/profiler.h"
#include "test_assert.h"
#if defined(TEST_MING3_TTS) && defined(TEST_MING3_AUDIO)
#include "engine/models/ming3_audio/talker_frontend.h"
#include "engine/models/ming3_tts/prompt.h"
#include <array>
#include <cstdlib>
#include <filesystem>
#endif

#if defined(TEST_OWSM) && defined(TEST_OWSM_CTC)
#include "engine/models/owsm/language.h"
#include "engine/models/owsm/model.h"
#include "engine/models/owsm_ctc/model.h"
#endif
#ifdef TEST_MAGPIE_TTS
#include "engine/models/magpie_tts/request.h"
#endif
#ifdef TEST_XTTS_V2
#include "engine/community_models/xtts_v2/tokenizer_text.h"
#endif

#include <chrono>
#include <iostream>

int main() try {
    using namespace engine;
    using test::require_eq;
    debug::configure_logging({true, std::nullopt});
    const auto start = std::chrono::steady_clock::now();
    using community_models::confucius4_r2t2::resolve_language;
    require_eq(resolve_language("  YUE "), "Cantonese", "dialect");
    require_eq(resolve_language("FIL"), "Filipino", "three-letter prompt code");
    require_eq(resolve_language("None"), "", "no prompt language");
    require_eq(resolve_language("ENG"), "Eng", "unmapped prompt name");
    require_eq(resolve_language("pt-BR"), "Pt-br", "preserve suffix in custom label");

    const auto translation = models::canary_asr::prompt_tokens("de", "fr", true);
    test::require(translation == std::vector<std::string>{
        "<|startofcontext|>", "<|startoftranscript|>", "<|emo:undefined|>", "<|de|>", "<|fr|>",
        "<|pnc|>", "<|noitn|>", "<|notimestamp|>", "<|nodiarize|>"}, "translation prompt");
    const auto asr_prompt = models::canary_asr::prompt_tokens("ja", "ja", false);
    test::require(asr_prompt[3] == "<|ja|>" && asr_prompt[4] == "<|ja|>" &&
                  asr_prompt[5] == "<|nopnc|>", "monolingual prompt");
    namespace kitten = models::kitten_tts;
    const kitten::KittenRoute route{kitten::KittenVariant::Mini08, "voice"};
    kitten::KittenAssets assets;
    assets.route = &route;
    assets.voices.try_emplace("voice");
    runtime::Transcript input;
    input.language = " American English ";
    require_eq(kitten::resolve_kitten_frontend_session_state(input, std::nullopt, assets).language_code,
               "en-us", "Mini 0.8 language alias");
    for (const auto * code : {"english", "eng", "en_US", "en-GB"}) {
        input.language = code;
        bool rejected = false;
        try { (void)kitten::resolve_kitten_frontend_session_state(input, std::nullopt, assets); }
        catch (const std::runtime_error &) { rejected = true; }
        test::require(rejected, std::string("unexpected Mini 0.8 alias ") + code);
    }

    const kitten::KittenRoute mini2{kitten::KittenVariant::Mini2, "unused"};
    assets.route = &mini2;
    assets.config = io::json::parse(R"({"default_voices":{"pt":"Ana","en":"John"}})");
    assets.voices.try_emplace("pt.ana");
    assets.voice_languages.emplace("pt.ana", "pt");
    input.language = "en";
    runtime::VoiceCondition voice;
    voice.style.emplace().language = "pt";
    const auto state = kitten::resolve_kitten_frontend_session_state(input, voice, assets);
    require_eq(state.voice_id, "pt.ana", "qualified voice");
    require_eq(state.language_code, "pt", "voice style wins");
    kitten::validate_kitten_frontend_session_state(input, voice, state, assets);
    test::require(models::piper_tts::accepts_language("en", "English") &&
                  !models::piper_tts::accepts_language("de", "English"), "voice mismatch");

    using models::qwen3_asr::supported_languages;
    const auto defaults = supported_languages(io::json::parse("{}"));
    test::require(defaults.size() == 31 && defaults[0] == "Auto" && defaults[3] == "Cantonese" &&
                  defaults[30] == "Macedonian", "default ASR inventory order");
    test::require(supported_languages(io::json::parse(R"({"support_languages":[]})")) ==
                  std::vector<std::string>{"Auto"}, "empty checkpoint inventory");
    test::require(supported_languages(io::json::parse(R"({"support_languages":["Zulu","German"]})")) ==
                  std::vector<std::string>{"Auto", "Zulu", "German"}, "checkpoint order");

    const auto check_codec = [](auto config) {
        config.codec_nothink_id = 1;
        config.codec_think_id = 2;
        config.codec_think_bos_id = 3;
        config.codec_think_eos_id = 4;
        config.speaker_id = {{"alex", 42}};
        config.speaker_dialect = {{"alex", "dialect"}};
        config.codec_language_id = {{"english", 11}, {"dialect", 27}};
        const std::string speaker = "Alex";
        using models::qwen3_tts::codec_condition;
        test::require(models::qwen3_tts::codec_languages(config.codec_language_id) ==
                      std::vector<std::string>{"Auto", "dialect", "english"}, "codec inventory");
        test::require(codec_condition(config, "Auto", nullptr, "test").prefix ==
                      std::vector<int32_t>{1, 3, 4}, "automatic codec prompt");
        for (const auto * hint : {"auto", "Chinese"}) {
            const auto cond = codec_condition(config, hint, &speaker, "test");
            test::require(cond.speaker == 42 && cond.prefix == std::vector<int32_t>{2, 3, 27, 4}, "dialect");
        }
        test::require(codec_condition(config, "English", &speaker, "test").prefix ==
                      std::vector<int32_t>{2, 3, 11, 4}, "explicit language overrides dialect");
    };
    check_codec(models::qwen3_tts::Qwen3TTSTalkerConfig{});
    check_codec(models::vieneu_v3_turbo::VieNeuTTSTalkerConfig{});

#if defined(TEST_OWSM) && defined(TEST_OWSM_CTC)
    const auto check_owsm = [](auto & model) {
        model.sentencepiece = {{7, 0, "<eng>"}, {9, 0, "<asr>"}, {14, 0, "<st_jpn>"}};
        const auto asr = models::owsm::language_prompt({}, model);
        test::require(asr.language_token == 6 && asr.task_token == 8 && !asr.target, "OWSM ASR");
        const auto st = models::owsm::language_prompt({{"language", "auto"}, {"target_language", "jpn"}}, model);
        test::require(st.language_token == -1 && st.task_token == 13 && st.target == "jpn", "OWSM translation");
    };
    models::owsm::OWSMV4Assets ar;
    check_owsm(ar);
    models::owsm_ctc::OWSMCTCV4Assets ctc;
    check_owsm(ctc);
#endif
#ifdef TEST_MAGPIE_TTS
    models::magpie_tts::MagpieTTSAssets magpie;
    runtime::TaskRequest request;
    request.text_input = runtime::Transcript{"test", "pt_BR"};
    const auto resolve_magpie = [&] {
        return models::magpie_tts::make_magpie_tts_request(magpie, request, std::nullopt).generation.language;
    };
    require_eq(resolve_magpie(), "pt-BR", "Portuguese locale");
    request.options["language"] = "ar_AE";
    require_eq(resolve_magpie(), "ar-AE", "option overrides transcript");
    request.options["language"] = "AR-sa";
    require_eq(resolve_magpie(), "ar-SA", "Arabic locale");
    request.options["language"] = "de-DE";
    require_eq(resolve_magpie(), "de", "base language");
#endif
#ifdef TEST_XTTS_V2
    require_eq(models::xtts_v2::xtts_v2_language_index("zh-cn"), 12, "XTTS language slot");
    require_eq(models::xtts_v2::xtts_v2_language_index("zh"), -1, "XTTS requires region");
#endif
    namespace mms = community_models::mms_forced_aligner;
    test::require(mms::kLanguages.equivalent("nl", "nld") && mms::kLanguages.equivalent("eng", "en"), "MMS equivalent codes");
    test::require(!mms::kLanguages.equivalent("en", "nl") && !mms::kLanguages.equivalent("EN", "en"), "MMS conflicts");
    mms::MmsVocabulary vocab;
    vocab.token_to_id.emplace("a", 1);
    for (const auto * code : {"en", "eng", "nl", "nld", "en-US", "EN", "other"}) {
        const auto result = mms::prepare_mms_text(vocab, "a", code, {mms::MmsTextNormalization::PreRomanized});
        const std::string language(code);
        require_eq(result.canonical_language, language == "en" ? "eng" : language == "nl" ? "nld" : language,
                   "pre-romanized transcript language");
    }
#if defined(TEST_MING3_TTS) && defined(TEST_MING3_AUDIO)
    if (const auto * directory = std::getenv("MING_TALKER_TOKENIZER")) {
        const std::filesystem::path root(directory);
        const tokenizers::LlamaBpeTokenizerSpec spec{{}, {}, root / "tokenizer_config.json",
            root / "tokenizer.json", tokenizers::LlamaBpePreTokenizer::Qwen2};
        const tokenizers::LlamaBpeTokenizer decoder(spec);
        const models::ming3_tts::MingPromptBuilder tts(spec);
        models::ming3_audio::MingAudioAssets audio;
        audio.resources.add_file("talker_tokenizer_config", root / "tokenizer_config.json");
        audio.resources.add_file("talker_tokenizer_json", root / "tokenizer.json");
        const models::ming3_audio::TalkerFrontend talker(audio);
        for (const auto & [hint, tts_name, audio_name] : std::vector<std::array<std::string, 3>>{
                 {"JA", "Japanese", "Japanese"}, {"japanese", "Japanese", "japanese"}, {"en", "English", ""}, {"zh-cn", "Chinese", ""},
                 {"yue", "Chinese", "yue"}, {"pt-BR", "pt-BR", "pt-BR"}, {" ENG ", "ENG", " ENG "}}) {
            models::ming3_tts::MingPromptOptions options;
            options.language = hint;
            const auto check = [&](const auto & prompt, const std::string & expected) {
                const auto decoded = decoder.decode(prompt.ids);
                test::require(expected.empty() ? decoded.find("Target language:") == std::string::npos
                    : decoded.find("Target language: " + expected + ".\n") != std::string::npos, "Ming hint " + options.language);
            };
            check(tts.build("Read the last line again.", options), tts_name);
            check(talker.build("Read the last line again.", "", hint, true), audio_name);
        }
        std::cout << "Ming prompt checks passed\n";
    }
#endif
    debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(start));
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
