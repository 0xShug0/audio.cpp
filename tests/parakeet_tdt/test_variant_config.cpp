#include "engine/community_models/parakeet_tdt/assets.h"
#include "engine/community_models/parakeet_tdt/decoder.h"
#include "engine/community_models/parakeet_tdt/frame_cleaner.h"
#include "engine/community_models/parakeet_tdt/routing.h"
#include "engine/community_models/parakeet_tdt/session.h"
#include "engine/community_models/parakeet_tdt/weights.h"
#include "engine/community_models/parakeet_tdt/word_timestamps.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/io/safetensors.h"
#include "engine/framework/model_spec/package.h"
#include "ggml-cpp.h"
#include "test_assert.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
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

// Fused and halved encoder matrices keep an F16 or Q8_0 package type, and their values.
void test_weight_storage(const std::filesystem::path & root) {
    using namespace engine;
    namespace parakeet = community_models::parakeet_tdt;
    using Storage = assets::TensorStorageType;
    const int64_t h = 64, channels = 2, frequencies = 16, kernel = 9, vocab = 3, dh = 32;
    std::vector<io::SafeTensorWriteEntry> tensors;
    int seed = 0;
    const auto add = [&](const std::string & name, std::vector<int64_t> shape, const std::string & dtype = "F32") {
        size_t count = 1;
        for (const auto dim : shape) count *= static_cast<size_t>(dim);
        std::vector<float> values(count);
        ++seed;
        for (size_t i = 0; i < count; ++i) values[i] = std::sin(static_cast<float>(i * 37 % 1009 + seed)) + 1.5F;
        std::vector<unsigned char> bytes(count * (dtype == "F32" ? sizeof(float) : sizeof(ggml_fp16_t)));
        if (dtype == "F16") ggml_fp32_to_fp16_row(values.data(), reinterpret_cast<ggml_fp16_t *>(bytes.data()), static_cast<int64_t>(count));
        else if (dtype == "BF16") ggml_fp32_to_bf16_row(values.data(), reinterpret_cast<ggml_bf16_t *>(bytes.data()), static_cast<int64_t>(count));
        else std::memcpy(bytes.data(), values.data(), bytes.size());
        tensors.push_back({name, dtype, std::move(shape), std::move(bytes)});
    };
    const auto linear = [&](const std::string & name, int64_t out, int64_t in) {
        add(name + ".weight", {out, in});
        add(name + ".bias", {out});
    };
    const std::string sub = "encoder.subsampling.";
    for (const auto * name : {"layers.0", "layers.2", "layers.3", "layers.5", "layers.6"}) {
        const int64_t size = name[7] == '3' || name[7] == '6' ? 1 : 3;
        add(sub + name + ".weight", {channels, size == 1 ? channels : 1, size, size});
        add(sub + name + ".bias", {channels});
    }
    linear(sub + "linear", h, channels * frequencies);
    // In the unconverted package, Q differs from K and V in layer 0 and V differs from Q and K in layer 1.
    const std::map<std::string, std::string> dtypes = {
        {"0.feed_forward1.linear2", "F16"}, {"0.self_attn.q_proj", "F16"}, {"1.feed_forward1.linear2", "BF16"},
        {"1.self_attn.q_proj", "F16"}, {"1.self_attn.k_proj", "F16"}, {"1.self_attn.v_proj", "BF16"}};
    for (const std::string layer : {"0.", "1."}) {
        const auto p = "encoder.layers." + layer;
        for (const auto * name : {"norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2", "norm_out", "conv.norm"}) {
            add(p + name + ".weight", {h});
            add(p + name + ".bias", {h});
        }
        add(p + "conv.norm.running_mean", {h});
        add(p + "conv.norm.running_var", {h});
        for (const auto * name : {"feed_forward1.linear1", "feed_forward1.linear2", "feed_forward2.linear1", "feed_forward2.linear2",
                                  "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "self_attn.relative_k_proj"}) {
            const auto dtype = dtypes.find(layer + name);
            add(p + name + ".weight", {h, h}, dtype == dtypes.end() ? "F32" : dtype->second);
        }
        add(p + "self_attn.bias_u", {1, h});
        add(p + "self_attn.bias_v", {1, h});
        add(p + "conv.pointwise_conv1.weight", {2 * h, h, 1});
        add(p + "conv.pointwise_conv2.weight", {h, h, 1});
        add(p + "conv.depthwise_conv.weight", {h, 1, kernel});
    }
    add("decoder.embedding.weight", {vocab, dh});
    for (const auto * kind : {"ih", "hh"}) {
        add(std::string("decoder.lstm.weight_") + kind + "_l0", {4 * dh, dh});
        add(std::string("decoder.lstm.bias_") + kind + "_l0", {4 * dh});
    }
    linear("decoder.decoder_projector", dh, dh);
    linear("encoder_projector", dh, h);
    linear("joint.head", vocab + 5, dh);
    const auto input = root / "storage.safetensors";
    io::write_safetensors_file(input, tensors);

    parakeet::ParakeetTDTAssets package;
    package.impl = &parakeet::kParakeetImplementation;
    package.config.vocab_size = vocab;
    package.config.decoder_hidden_size = dh;
    package.config.decoder_layers = 1;
    package.config.durations = {0, 1, 2, 3, 4};
    package.config.frontend.feature_size = frequencies * 8;
    auto & encoder = package.config.encoder;
    encoder.hidden_size = encoder.intermediate_size = h;
    encoder.layers = 2;
    encoder.heads = 1;
    encoder.conv_kernel = kernel;
    encoder.subsampling_factor = 8;
    encoder.subsampling_channels = channels;
    encoder.subsampling_kernel = 3;

    core::BackendConfig backend;
    backend.type = core::BackendType::Cpu;
    core::ExecutionContext execution(backend);
    const auto require_weights = [&](Storage matmul, const std::string & label, ggml_type ff1_0, ggml_type ff1_1,
                                     ggml_type ff2, ggml_type qkv) {
        const auto weights = parakeet::load_parakeet_weights(package, execution.backend(), backend.type, matmul, Storage::Native, 4 * 1024 * 1024);
        const auto check = [&](const core::TensorValue & value, const std::vector<std::string> & names, float scale, ggml_type expected_type) {
            engine::test::require(value.tensor->type == expected_type,
                label + ": " + names.front() + " is stored as " + ggml_type_name(value.tensor->type));
            std::vector<uint8_t> bytes(ggml_nbytes(value.tensor));
            ggml_backend_tensor_get(value.tensor, bytes.data(), 0, bytes.size());
            std::vector<float> actual(static_cast<size_t>(ggml_nelements(value.tensor))), expected;
            if (expected_type == GGML_TYPE_F32) std::memcpy(actual.data(), bytes.data(), bytes.size());
            else ggml_get_type_traits(expected_type)->to_float(bytes.data(), actual.data(), static_cast<int64_t>(actual.size()));
            for (const auto & name : names)
                for (const float source : package.source->require_f32(name)) expected.push_back(source * scale);
            engine::test::require(actual == expected, label + ": " + names.front() + " values");
        };
        check(weights->encoder.subsampling.projection.weight, {sub + "linear.weight"}, 8.0F, GGML_TYPE_F32);
        for (size_t i = 0; i < 2; ++i) {
            const auto & layer = weights->encoder.layers.at(i);
            const auto p = "encoder.layers." + std::to_string(i) + ".";
            check(layer.ff1_linear2.weight, {p + "feed_forward1.linear2.weight"}, 0.5F, i == 0 ? ff1_0 : ff1_1);
            check(layer.ff2_linear2.weight, {p + "feed_forward2.linear2.weight"}, 0.5F, ff2);
            check(*layer.self_attn.qkv_weight, {p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight",
                                                p + "self_attn.v_proj.weight"}, 1.0F, qkv);
        }
    };
    const auto f32 = GGML_TYPE_F32, f16 = GGML_TYPE_F16, q8_0 = GGML_TYPE_Q8_0;
    package.source = assets::open_tensor_source(input);
    require_weights(Storage::Native, "mixed", f16, f32, f32, f32);
    for (const auto & [storage, type] : std::vector<std::pair<Storage, ggml_type>>{
             {Storage::F32, f32}, {Storage::F16, f16}, {Storage::BF16, f32}, {Storage::Q8_0, q8_0}, {Storage::Q4_0, f32}}) {
        const std::string label = ggml_type_name(assets::ggml_type_for_tensor_storage(storage));
        const auto path = root / ("storage-" + label + ".gguf");
        assets::convert_tensor_source_to_gguf(input, path, storage, true, false);
        package.source = assets::open_tensor_source(path);
        require_weights(Storage::Native, label, type, type, type, type);
        require_weights(Storage::F32, label + " with f32 requested", f32, f32, f32, f32);
        if (storage != Storage::Q8_0) continue;

        package.source.reset();
        const ggml_fp16_t scales[] = {0x0000, 0x0001, 0x0002, 0x0003, 0x0005, 0x0400, 0x07ff, 0x3c00};
        const ggml_fp16_t halves[] = {0x0000, 0x0000, 0x0001, 0x0002, 0x0002, 0x0200, 0x0400, 0x3800};
        const size_t stride = ggml_type_size(q8_0);
        std::vector<uint8_t> blocks(std::size(scales) * stride, 1);
        for (size_t i = 0; i < std::size(scales); ++i)
            std::memcpy(blocks.data() + i * stride, &scales[i], sizeof(scales[i]));
        {
            gguf_context_ptr meta(gguf_init_from_file(path.string().c_str(), {true, nullptr}));
            engine::test::require(meta != nullptr, "Q8_0 fixture metadata");
            std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
            for (const auto * name : {"encoder.layers.0.self_attn.q_proj.weight", "encoder.layers.0.feed_forward1.linear2.weight"}) {
                const auto id = gguf_find_tensor(meta.get(), name);
                engine::test::require(id >= 0 && gguf_get_tensor_type(meta.get(), id) == q8_0, name);
                file.seekp(gguf_get_data_offset(meta.get()) + gguf_get_tensor_offset(meta.get(), id));
                file.write(reinterpret_cast<const char *>(blocks.data()), blocks.size());
                engine::test::require(file.good(), "write Q8_0 fixture");
            }
        }
        package.source = assets::open_tensor_source(path);
        const auto weights = parakeet::load_parakeet_weights(package, execution.backend(), backend.type,
                                                            Storage::Native, Storage::Native, 4 * 1024 * 1024);
        const auto & layer = weights->encoder.layers.front();
        std::vector<uint8_t> actual(blocks.size());
        ggml_backend_tensor_get(layer.self_attn.qkv_weight->tensor, actual.data(), 0, actual.size());
        engine::test::require(actual == blocks, "QKV changed the original Q8_0 blocks");
        for (size_t i = 0; i < std::size(halves); ++i)
            std::memcpy(blocks.data() + i * stride, &halves[i], sizeof(halves[i]));
        ggml_backend_tensor_get(layer.ff1_linear2.weight.tensor, actual.data(), 0, actual.size());
        engine::test::require(actual == blocks, "Q8_0 scale rounding, underflow or integer payload");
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
        std::vector<std::string>{"▁Artemis", "▁", "1", "▁flight", "▁normes", "▁belges", ":", "▁le"}, "▁", true);
    assets->config.frontend.hop_length = 1;
    assets->config.encoder.subsampling_factor = 1;
    assets->config.blank_token_id = 8;
    assets->config.pad_token_id = 9;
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
        const auto phrase = decoder.format_tokens({4, 5, 1, 6, 7}, {0, 10, 30, 40, 50},
                                                  {5, 10, 2, 0, 5}, options, 120);
        const auto & timed = phrase.word_timestamps;
        if (word_end == ParakeetWordEnd::TokenDuration) {
            engine::test::require(timed.size() == 3 && timed[1].word == "belges:" && timed[2].word == "le",
                                  "stateless punctuation attaches across a bare marker");
            engine::test::require(timed[1].span.start_sample == 10 && timed[1].span.end_sample == 20,
                                  "neither the marker nor the colon extends speech");
            engine::test::require(phrase.word_token_ends == std::vector<size_t>({1, 4, 5}),
                                  "overlap ownership includes the marker and colon");
        } else {
            engine::test::require(timed.size() == 4 && timed[2].word == ":",
                                  "next-word timing keeps the explicit boundary");
        }
    }
}

void test_word_end_strategy() {
    using namespace engine::community_models::parakeet_tdt;
    engine::test::require(parse_word_end_strategy("next_word") == ParakeetWordEnd::NextWord &&
                              parse_word_end_strategy("last_token") == ParakeetWordEnd::TokenDuration,
                          "both word_end_strategy values are known");
    bool refused = false;
    try {
        (void)parse_word_end_strategy("last_word");
    } catch (const engine::runtime::InvalidRequestError &) {
        refused = true;
    }
    engine::test::require(refused, "an unknown word_end_strategy is refused");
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
    words = token_duration_word_timestamps({
        {"by125", 0, 2, false}, {" ", 2, 1, true}, {",", 3, 0, true}, {"000", 4, 1, false}}, 10);
    engine::test::require(words.size() == 2 && words[1].word == ",000" && words[1].span.start_sample == 2,
                          "a bare marker before punctuation starts a new word");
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

void test_missed_speech() {
    using namespace engine::community_models::parakeet_tdt;
    const auto word = [](int64_t start, int64_t end) {
        engine::runtime::WordTimestamp out;
        out.span = {start, end};
        return out;
    };
    const auto heard = [](int64_t start, int64_t end) {
        engine::runtime::SpeechSegment out;
        out.span = {start, end};
        return out;
    };
    const std::vector<engine::runtime::WordTimestamp> words = {word(120, 150), word(150, 180), word(600, 640)};
    // Speech runs on after the second word, stops twice, and ends with a passage after the last word.
    const auto missed = find_missed_speech(
        words, {heard(100, 260), heard(300, 420), heard(590, 700), heard(760, 900)}, {100, 1000}, 100);
    engine::test::require_eq(missed.size(), size_t(2), "gaps with enough speech");
    engine::test::require_eq(missed[0].next_word, size_t(2), "words of the first gap go before the third word");
    engine::test::require(missed[0].gap.start_sample == 180 && missed[0].gap.end_sample == 600, "gap between two words");
    engine::test::require_eq(missed[0].speech.size(), size_t(3), "all speech of the gap");
    engine::test::require(missed[0].speech.front().span.start_sample == 180 &&
                              missed[0].speech.back().span.end_sample == 600,
                          "speech is limited to the gap");
    engine::test::require_eq(missed[1].next_word, size_t(3), "words of the last gap go to the end");
    engine::test::require(missed[1].speech.front().span.start_sample == 640 &&
                              missed[1].speech.back().span.end_sample == 900,
                          "speech after the last word");
    engine::test::require(find_missed_speech(words, {heard(100, 180), heard(590, 640)}, {100, 1000}, 100).empty(),
                          "a pause is not missed speech");
    engine::test::require(find_missed_speech(words, {heard(100, 270)}, {100, 1000}, 100).empty(),
                          "short speech without a word is left alone");
    const auto silent = find_missed_speech({}, {heard(0, 300)}, {100, 1000}, 100);
    engine::test::require(silent.size() == 1 && silent[0].next_word == 0 &&
                              silent[0].speech.front().span.start_sample == 100,
                          "a span without any word");

    // At 10 samples a second: pauses over 0.5 s, padding 0.1 s, parts from 1 s to 0.9 of a 30 s chunk.
    const auto retries = [&](std::vector<engine::runtime::SpeechSegment> speech, engine::runtime::TimeSpan gap,
                             int64_t max_samples) {
        return plan_missed_speech_retries({0, gap, std::move(speech)}, 5, 1, 10, max_samples);
    };
    const auto parts = retries({heard(100, 120), heard(124, 150), heard(170, 175), heard(190, 230)}, {100, 240}, 270);
    engine::test::require_eq(parts.size(), size_t(2), "cut at the long pauses, without the short part");
    engine::test::require(parts[0].start_sample == 100 && parts[0].end_sample == 151, "a short pause is kept");
    engine::test::require(parts[1].start_sample == 189 && parts[1].end_sample == 231, "padding inside the gap");
    engine::test::require(retries({heard(0, 300)}, {0, 300}, 270).empty(), "a whole chunk is not decoded again");
    engine::test::require(retries({heard(300, 320)}, {300, 320}, 18).empty(), "nor is a short whole chunk");
    const auto nearly_full = retries({heard(100, 399)}, {100, 399}, 300);
    engine::test::require(nearly_full.size() == 1 && nearly_full[0].start_sample == 100 &&
                              nearly_full[0].end_sample == 399,
                          "padding adds no empty part of its own");

    engine::test::require(is_reliable_retry(4, {3, 5, 5, 5, 9, 12}), "ordinary speech");
    engine::test::require(!is_reliable_retry(4, {3, 5, 5, 5, 5, 12}), "too many tokens on one frame");
    engine::test::require(!is_reliable_retry(1, {3, 5}), "one word for seconds of speech");
    engine::test::require(!is_reliable_retry(0, {}), "no words");

    std::vector<engine::runtime::WordTimestamp> crowded = {word(0, 160), word(160, 160), word(160, 200), word(320, 320)};
    separate_words(crowded, 80, 1000);
    engine::test::require(crowded[0].span.end_sample == 160 && crowded[1].span.start_sample == 160 &&
                              crowded[1].span.end_sample == 200 && crowded[2].span.start_sample == 200 &&
                              crowded[2].span.end_sample == 240 && crowded[3].span.end_sample == 400,
                          "every word has a length and none overlap");
    std::vector<engine::runtime::WordTimestamp> last = {word(320, 320), word(320, 320)};
    separate_words(last, 80, 360);
    engine::test::require(last[0].span.end_sample == 340 && last[1].span.start_sample == 340 &&
                              last[1].span.end_sample == 360,
                          "words on the last frame stay inside the audio");

    auto spoken = words;
    spoken[0].word = "Et";
    spoken[1].word = "alors?";
    spoken[2].word = "Oui.";
    const std::string text = "Et alors ? Oui.";
    engine::test::require_eq(word_text_position(text, spoken, 0), size_t(0), "text of the first word");
    engine::test::require_eq(word_text_position(text, spoken, 1), size_t(3), "text of the second word");
    engine::test::require_eq(word_text_position(text, spoken, 2), size_t(11), "a space before punctuation is kept");
    engine::test::require_eq(word_text_position(text, spoken, 3), text.size(), "after the last word");
    engine::test::require_eq(word_text_position("", {}, 0), size_t(0), "empty text");
}

int main() {
    const auto root = std::filesystem::temp_directory_path() /
        ("audiocpp-parakeet-variant-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!std::filesystem::create_directory(root)) return 1;
    try {
        test_config(root);
        test_weight_storage(root);
        test_word_end_strategy();
        test_token_duration_timestamps();
        test_stateless_punctuation();
        test_lone_space_starts_word();
        test_missed_speech();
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
