#include "engine/community_models/parakeet_tdt/assets.h"
#include "engine/community_models/parakeet_tdt/decoder.h"
#include "engine/community_models/parakeet_tdt/frame_cleaner.h"
#include "engine/community_models/parakeet_tdt/routing.h"
#include "engine/community_models/parakeet_tdt/session.h"
#include "engine/community_models/parakeet_tdt/word_timestamps.h"
#include "engine/framework/io/safetensors.h"
#include "engine/framework/model_spec/package.h"
#include "test_assert.h"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void write(const std::filesystem::path & path, const std::string & data) {
    std::ofstream(path, std::ios::binary) << data;
}

std::string config(const std::string & encoder_extra = "", const std::string & root_extra = "") {
    return R"json({"model_type":"parakeet_tdt","vocab_size":3,"blank_token_id":2,"pad_token_id":0,
      "decoder_hidden_size":4,"num_decoder_layers":2,"max_symbols_per_step":10,"durations":[0,1,2,3,4],
      "encoder_config":{"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":1,
        "conv_kernel_size":9,"subsampling_factor":8,"subsampling_conv_channels":8,
        "subsampling_conv_kernel_size":3,"subsampling_conv_stride":2,"max_position_embeddings":32)json"
        + encoder_extra + "}" + root_extra + "}";
}

void test_config(const std::filesystem::path & root) {
    const float value = 1.f;
    std::vector<unsigned char> bytes(sizeof(value));
    std::memcpy(bytes.data(), &value, sizeof(value));
    engine::io::write_safetensors_file(root / "model.safetensors", {{"dummy.weight", "F32", {1}, bytes}});
    write(root / "processor_config.json", R"json({"feature_extractor":{"sampling_rate":16000,
        "feature_size":128,"n_fft":512,"win_length":400,"hop_length":160,"preemphasis":0.97}})json");
    write(root / "tokenizer.json", R"json({"model":{"type":"BPE","vocab":{"<unk>":0,"hello":1,"<blank>":2},"merges":[]}})json");
    engine::model_spec::ScopedSpecOverride spec(
        std::filesystem::path(ENGINE_REPO_ROOT) / "model_specs/parakeet_tdt.json", root);
    write(root / "config.json", config());
    auto base = engine::community_models::parakeet_tdt::load_parakeet_assets(root);
    engine::test::require(base->config.variant.empty(), "stock variant unchanged");
    engine::test::require_eq(base->config.word_timestamp_mode, std::string("default"), "stock timestamp policy unchanged");
    engine::test::require(base->config.encoder.scale_input, "scale_input defaults to true");
    engine::test::require(base->config.encoder.subsampling_scale_mode ==
        engine::community_models::parakeet_tdt::ParakeetSubsamplingScaleMode::Legacy, "unmarked package retains legacy scaling");
    write(root / "config.json", config(",\"scale_input\":false"));
    auto legacy = engine::community_models::parakeet_tdt::load_parakeet_assets(root);
    engine::test::require(legacy->config.encoder.subsampling_scale_mode ==
        engine::community_models::parakeet_tdt::ParakeetSubsamplingScaleMode::Legacy && legacy->config.encoder.scale_input,
        "unmarked package ignores upstream scale_input=false");
    write(root / "config.json", config(",\"subsampling_scale_mode\":\"legacy\",\"scale_input\":false"));
    legacy = engine::community_models::parakeet_tdt::load_parakeet_assets(root);
    engine::test::require(legacy->config.encoder.subsampling_scale_mode ==
        engine::community_models::parakeet_tdt::ParakeetSubsamplingScaleMode::Legacy, "explicit legacy mode");
    write(root / "config.json", config(",\"subsampling_scale_mode\":\"config\",\"scale_input\":false"));
    auto nofold = engine::community_models::parakeet_tdt::load_parakeet_assets(root);
    engine::test::require(nofold->config.encoder.subsampling_scale_mode ==
        engine::community_models::parakeet_tdt::ParakeetSubsamplingScaleMode::FromConfig && !nofold->config.encoder.scale_input,
        "marked package honours scale_input=false");
    write(root / "config.json", config(",\"subsampling_scale_mode\":\"config\",\"scale_input\":true"));
    auto fold = engine::community_models::parakeet_tdt::load_parakeet_assets(root);
    engine::test::require(fold->config.encoder.scale_input, "marked package honours scale_input=true");
    write(root / "config.json", config(",\"subsampling_scale_mode\":\"config\""));
    fold = engine::community_models::parakeet_tdt::load_parakeet_assets(root);
    engine::test::require(fold->config.encoder.scale_input, "marked package defaults scale_input to true");
    write(root / "config.json", config("", ",\"word_timestamp_mode\":\"token_duration\",\"audiocpp_punctuation_token_ids\":[1,0]"));
    auto timed = engine::community_models::parakeet_tdt::load_parakeet_assets(root);
    engine::test::require(timed->config.variant.empty(), "timestamp policy does not select Phonon");
    engine::test::require_eq(timed->config.word_timestamp_mode, std::string("token_duration"), "Phonon timestamp policy");
    engine::test::require_eq(timed->config.punctuation_token_ids.front(), int32_t(0), "punctuation ids sorted");
    write(root / "config.json", config("", ",\"variant\":\"phonon2\""));
    auto phonon = engine::community_models::parakeet_tdt::load_parakeet_assets(root);
    engine::test::require_eq(phonon->config.variant, std::string("phonon2"), "explicit Phonon variant");
    using namespace engine::community_models::parakeet_tdt;
    engine::test::require(phonon->impl == &kParakeetImplementation,
                         "variant metadata does not select an implementation");
    auto explicit_phonon = load_parakeet_assets(root, "phonon2_asr");
    engine::test::require(explicit_phonon->impl == &kPhononImplementation,
                         "Phonon family selects its registered implementation");
    engine::test::require_eq(phonon->config.word_timestamp_mode, std::string("default"), "variant does not override timestamp policy");
    write(root / "config.json", config("", ",\"variant\":\"underdog_bark3_pro\""));
    auto bark = engine::community_models::parakeet_tdt::load_parakeet_assets(root);
    engine::test::require(bark->impl == &kParakeetImplementation,
                         "Bark variant metadata does not override the family");
    auto explicit_bark = load_parakeet_assets(root, "underdog_bark3");
    engine::test::require(explicit_bark->impl == &kBarkImplementation,
                         "Bark family selects its registered implementation");
    engine::test::require_eq(bark->config.variant, std::string("underdog_bark3_pro"), "explicit Bark variant");
    engine::test::require_eq(bark->config.word_timestamp_mode, std::string("default"), "Bark retains standard TDT timing policy");
    write(root / "config.json", config("", ",\"variant\":\"underdog_bark3_plus\""));
    auto plus = engine::community_models::parakeet_tdt::load_parakeet_assets(root);
    engine::test::require_eq(plus->config.variant, std::string("underdog_bark3_plus"), "explicit Bark Plus variant");
    engine::test::require_eq(plus->config.word_timestamp_mode, std::string("default"), "Plus retains standard TDT timing policy");
    write(root / "config.json", config("", ",\"variant\":\"underdog_bark3_standard\""));
    auto standard = engine::community_models::parakeet_tdt::load_parakeet_assets(root);
    engine::test::require_eq(standard->config.variant, std::string("underdog_bark3_standard"), "explicit standard Bark variant");
    engine::test::require_eq(standard->config.word_timestamp_mode, std::string("default"), "standard Bark retains TDT timing policy");
    for (const auto & bad : {config(",\"subsampling_scale_mode\":\"unknown\""),
                            config(",\"subsampling_scale_mode\":1"),
                            config(",\"subsampling_scale_mode\":\"config\",\"scale_input\":\"false\""),
                            config("", ",\"word_timestamp_mode\":\"token_duration\""),
                            config("", ",\"word_timestamp_mode\":\"rounded\""),
                            config("", ",\"audiocpp_punctuation_token_ids\":[3]"),
                            config("", ",\"audiocpp_punctuation_token_ids\":[0.5]"),
                            config("", ",\"audiocpp_matmul_precision\":\"f32\""),
                            config(",\"subsampling_input_scale\":1")}) {
        write(root / "config.json", bad);
        bool rejected = false;
        try { (void)engine::community_models::parakeet_tdt::load_parakeet_assets(root); }
        catch (const std::runtime_error &) { rejected = true; }
        engine::test::require(rejected, "invalid or obsolete package policy rejected");
    }
}

// Formatting needs predictor dimensions, but must never execute a graph.
class TimestampPredictor final : public engine::community_models::parakeet_tdt::Predictor {
public:
    std::array<int64_t, 2> state_widths() const override { return {1, 1}; }
    engine::community_models::parakeet_tdt::PredictorOutput build(
        engine::core::ModuleBuildContext &, const engine::core::TensorValue &,
        const std::vector<engine::core::TensorValue> &,
        const std::vector<engine::core::TensorValue> &) const override {
        throw std::runtime_error("timestamp fixture must not build predictor graphs");
    }
};

void test_stateless_punctuation() {
    using namespace engine::community_models::parakeet_tdt;
    auto assets = std::make_shared<ParakeetTDTAssets>();
    assets->tokenizer = std::make_shared<engine::tokenizers::HuggingFaceTokenizerJson>(
        std::vector<std::string>{"▁hello", ",", "▁world", "。", "▁!"}, "▁", true);
    assets->config.frontend.hop_length = 1;
    assets->config.encoder.subsampling_factor = 1;
    assets->config.blank_token_id = 5;
    assets->config.pad_token_id = 6;
    auto weights = std::make_shared<ParakeetWeights>();
    weights->decoder.predictor = std::make_shared<TimestampPredictor>();
    engine::core::BackendConfig backend;
    backend.type = engine::core::BackendType::Cpu;
    engine::core::ExecutionContext execution(backend);
    ParakeetTDTDecoderRuntime decoder(assets, weights, execution, 65536);
    ParakeetDecodeOptions options;
    // The default NextWord policy must retain its existing timestamps.
    auto legacy = decoder.format_tokens({0, 1, 2}, {10, 70, 90}, {10, 0, 10}, options, 120);
    engine::test::require_eq(legacy.word_timestamps.front().span.end_sample, int64_t(90),
                             "default word endings remain next-word boundaries");
    options.word_end = ParakeetWordEnd::TokenDuration;
    for (const auto * mode : {"default", "token_duration"}) {
        assets->config.word_timestamp_mode = mode;
        assets->config.punctuation_token_ids = {1, 3, 4};
        for (const int32_t punctuation : {1, 3, 4}) {
            auto early = decoder.format_tokens({0, punctuation, 2}, {10, 20, 90}, {10, 0, 10}, options, 120);
            auto delayed = decoder.format_tokens({0, punctuation, 2}, {10, 70, 90}, {10, 0, 10}, options, 120);
            engine::test::require_eq(delayed.word_timestamps.size(), size_t(2), "punctuation stays attached");
            engine::test::require_eq(delayed.word_timestamps.front().span.end_sample, int64_t(20),
                                     "delayed punctuation uses the preceding token end");
            const auto & a = early.word_timestamps.front().span;
            const auto & b = delayed.word_timestamps.front().span;
            // Boundary 40: before refinement the two windows own the same word.
            const int selected = (a.start_sample + a.end_sample < 80 ? 1 : 0) +
                                 (b.start_sample + b.end_sample >= 80 ? 1 : 0);
            engine::test::require_eq(selected, 1,
                                     "overlapping windows retain the word once despite delayed punctuation");
            engine::test::require(delayed.word_token_ends == std::vector<size_t>({2, 3}),
                                 "punctuation token retained in its original word range");
        }
    }
    assets->config.word_timestamp_mode = "default";
    auto leading = decoder.format_tokens({1, 0}, {5, 10}, {2, 10}, options, 120);
    engine::test::require_eq(leading.word_timestamps.front().span.start_sample, int64_t(5),
                             "leading punctuation without a preceding token keeps its timing");
    auto chained = decoder.format_tokens({0, 1, 3, 2}, {10, 70, 80, 90}, {10, 0, 0, 10}, options, 120);
    engine::test::require_eq(chained.word_timestamps.front().span.end_sample, int64_t(20),
                             "consecutive punctuation remains at the last speech token end");
}

// SentencePiece writes a space before a digit as a token of its own, so "Artemis 1"
// arrives as "▁Artemis", "▁", "1".
void test_lone_space_starts_word() {
    using namespace engine::community_models::parakeet_tdt;
    auto assets = std::make_shared<ParakeetTDTAssets>();
    assets->tokenizer = std::make_shared<engine::tokenizers::HuggingFaceTokenizerJson>(
        std::vector<std::string>{"▁Artemis", "▁", "1", "▁flight"}, "▁", true);
    assets->config.frontend.hop_length = 1;
    assets->config.encoder.subsampling_factor = 1;
    assets->config.blank_token_id = 4;
    assets->config.pad_token_id = 5;
    auto weights = std::make_shared<ParakeetWeights>();
    weights->decoder.predictor = std::make_shared<TimestampPredictor>();
    engine::core::BackendConfig backend;
    backend.type = engine::core::BackendType::Cpu;
    engine::core::ExecutionContext execution(backend);
    ParakeetTDTDecoderRuntime decoder(assets, weights, execution, 65536);
    ParakeetDecodeOptions options;
    for (const auto word_end : {ParakeetWordEnd::NextWord, ParakeetWordEnd::TokenDuration}) {
        options.word_end = word_end;
        auto result = decoder.format_tokens({0, 1, 2, 3}, {10, 30, 32, 50}, {10, 2, 8, 10}, options, 120);
        std::vector<std::string> words;
        for (const auto & word : result.word_timestamps) words.push_back(word.word);
        engine::test::require(words == std::vector<std::string>({"Artemis", "1", "flight"}),
                             "a lone space token starts the next word");
    }
}

void test_token_duration_timestamps() {
    using namespace engine::community_models::parakeet_tdt;
    std::vector<size_t> word_piece_ends;
    auto words = token_duration_word_timestamps({
        {" Hi", 0, 10, false}, {" !", 10, 0, true}, {" there", 30, 4, false}}, 40, &word_piece_ends);
    engine::test::require_eq(words.size(), size_t(2), "punctuation attached to previous word");
    engine::test::require(words[0].word == "Hi !", "preserve punctuation spacing");
    engine::test::require_eq(words[0].span.end_sample, int64_t(10), "zero duration is not stretched over silence");
    engine::test::require(word_piece_ends == std::vector<size_t>({2, 3}),
                         "word ownership includes punctuation tokens without consuming the next word");
    word_piece_ends.clear();
    words = token_duration_word_timestamps({
        {" ", 3, 0, true}, {"word", 4, 2, false}, {" .", 6, 0, true}, {" next", 8, 4, false}}, 10, &word_piece_ends);
    engine::test::require_eq(words[0].span.start_sample, int64_t(3), "bare marker retains its timing");
    engine::test::require_eq(words[0].span.end_sample, int64_t(6), "last token duration determines end");
    engine::test::require_eq(words[1].span.end_sample, int64_t(10), "last word clamped to actual audio length");
    engine::test::require(word_piece_ends == std::vector<size_t>({3, 4}),
                         "bare markers remain part of their word token range");
    engine::test::require(token_duration_word_timestamps({{" ", 0, 1, true}}, 10).empty(), "whitespace produces no word");
}
void test_fluid_speech() {
    using namespace engine::community_models::parakeet_tdt;
    engine::test::require(&implementation_for_family("fluid_speech") == &kFluidSpeechImplementation &&
                             kFluidSpeechImplementation.load_encoder_input_block == load_frame_cleaner,
                         "Fluid Speech selects the frame cleaner");
    engine::test::require(kParakeetImplementation.load_encoder_input_block == nullptr, "stock Parakeet has no input block");
    engine::test::require_eq(make_fluid_speech_loader()->family(), std::string("fluid_speech"), "Fluid Speech public family");
    engine::test::require(engine::model_spec::model_contract("fluid_speech").has_value(), "Fluid Speech family contract");
    const auto parse = [](const std::string & extra) {
        return parse_frame_cleaner_config(engine::io::json::parse(R"({"encoder_config":{"hidden_size":8)" + extra + "}}"));
    };
    const auto config = parse(R"(,"frame_cleaner_dim":8,"frame_cleaner_kernel":15)");
    engine::test::require(config.dim == 8 && config.kernel == 15, "frame cleaner sizes");
    for (const auto * bad : {"", R"(,"frame_cleaner_dim":8)", R"(,"frame_cleaner_kernel":15)",
                             R"(,"frame_cleaner_dim":0,"frame_cleaner_kernel":15)",
                             R"(,"frame_cleaner_dim":8,"frame_cleaner_kernel":14)"}) {
        bool threw = false;
        try {
            (void)parse(bad);
        } catch (const std::exception &) {
            threw = true;
        }
        engine::test::require(threw, "invalid frame cleaner config rejected");
    }
}
}  // namespace

int main() {
    const auto root = std::filesystem::temp_directory_path() /
        ("audiocpp-parakeet-variant-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!std::filesystem::create_directory(root)) return 1;
    try {
        test_config(root);
        test_token_duration_timestamps();
        test_stateless_punctuation();
        test_lone_space_starts_word();
        engine::test::require(
            &engine::community_models::parakeet_tdt::implementation_for_family("haas_asr") ==
                &engine::community_models::parakeet_tdt::kHaasImplementation, "Haas selects its registered KDA implementation");
        engine::test::require_eq(engine::community_models::parakeet_tdt::make_haas_asr_loader()->family(),
                                std::string("haas_asr"), "Haas public family");
        engine::test::require(engine::model_spec::model_contract("haas_asr").has_value(), "Haas family contract");
        test_fluid_speech();
        const auto phonon_contract = engine::model_spec::model_contract("phonon2_asr");
        const auto bark_contract = engine::model_spec::model_contract("underdog_bark3");
        engine::test::require(phonon_contract.has_value() && bark_contract.has_value(), "dedicated family contracts");
        engine::test::require(phonon_contract->session_option_keys.count("phonon2_asr.matmul_weight_type") == 1,
                             "Phonon session options use its public family namespace");
        engine::test::require(bark_contract->session_option_keys.count("underdog_bark3.matmul_weight_type") == 1,
                             "Bark session options use its public family namespace");
        engine::test::require(phonon_contract->request_option_keys.count("hotwords") == 1 &&
                             bark_contract->request_option_keys.count("hotwords") == 1, "registered hotword contracts");
        engine::test::require_eq(engine::community_models::parakeet_tdt::make_phonon2_asr_loader()->family(),
                                std::string("phonon2_asr"), "Phonon public family");
        engine::test::require_eq(engine::community_models::parakeet_tdt::make_underdog_bark3_loader()->family(),
                                std::string("underdog_bark3"), "Bark public family");
        std::filesystem::remove_all(root);
        std::cout << "PASS: legacy defaults, Phonon and Bark variant policies\n";
        return 0;
    } catch (const std::exception & error) {
        std::filesystem::remove_all(root);
        std::cerr << error.what() << '\n';
        return 1;
    }
}
