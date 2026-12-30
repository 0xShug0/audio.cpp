#include "engine/models/nemotron_3_diar/assets.h"
#include "engine/models/nemotron_3_diar/frontend.h"

#include "engine/framework/model_spec/package.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>

namespace engine::models::nemotron_3_diar {
namespace {

ModelConfig parse_model_config(const assets::ResourceBundle & resources) {
    const auto root = resources.parse_json("config");
    const auto & encoder = root.require("encoder");
    const auto & head = root.require("head");
    const auto & streaming = root.require("streaming");
    ModelConfig config;
    config.num_speakers = root.require("num_speakers").as_i64();
    config.high_resolution = root.require("high_resolution").as_bool();
    config.output_subsampling_factor = root.require("output_subsampling_factor").as_i64();
    config.encoder.feature_size = encoder.require("feat_in").as_i64();
    config.encoder.hidden_size = encoder.require("hidden_size").as_i64();
    config.encoder.intermediate_size = encoder.require("intermediate_size").as_i64();
    config.encoder.heads = encoder.require("num_attention_heads").as_i64();
    config.encoder.layers = encoder.require("num_hidden_layers").as_i64();
    config.encoder.subsampling_factor = encoder.require("subsampling_factor").as_i64();
    config.encoder.rope_theta = encoder.require("rope_theta").as_f32();
    config.encoder.layer_norm_eps = encoder.require("layer_norm_eps").as_f32();
    config.head.hidden_size = head.require("hidden_size").as_i64();
    config.head.upsample_factor = head.require("upsample_factor").as_i64();
    config.head.upsample_kernel_size = head.require("upsample_kernel_size").as_i64();
    config.streaming.spkcache_len = streaming.require("spkcache_len").as_i64();
    config.streaming.fifo_len = streaming.require("fifo_len").as_i64();
    config.streaming.chunk_len = streaming.require("chunk_len").as_i64();
    config.streaming.chunk_left_context = streaming.require("chunk_left_context").as_i64();
    config.streaming.chunk_right_context = streaming.require("chunk_right_context").as_i64();
    config.streaming.spkcache_update_period = streaming.require("spkcache_update_period").as_i64();
    config.streaming.spkcache_sil_frames_per_spk = streaming.require("spkcache_sil_frames_per_spk").as_i64();
    config.streaming.pred_score_threshold = streaming.require("pred_score_threshold").as_f32();
    config.streaming.scores_boost_latest = streaming.require("scores_boost_latest").as_f32();
    config.streaming.sil_threshold = streaming.require("sil_threshold").as_f32();
    config.streaming.strong_boost_rate = streaming.require("strong_boost_rate").as_f32();
    config.streaming.weak_boost_rate = streaming.require("weak_boost_rate").as_f32();
    config.streaming.min_pos_scores_rate = streaming.require("min_pos_scores_rate").as_f32();
    config.streaming.max_index = streaming.require("max_index").as_i64();
    if (config.num_speakers != 8 || !config.high_resolution ||
        config.encoder.subsampling_factor != config.head.upsample_factor) {
        throw std::runtime_error("Nemotron 3 Diarization configuration is unsupported");
    }
    return config;
}

FeatureConfig parse_feature_config(const assets::ResourceBundle & resources) {
    const auto root = resources.parse_json("processor");
    const auto & feature = root.require("feature_extractor");
    FeatureConfig config;
    config.sample_rate = feature.require("sampling_rate").as_i64();
    config.n_fft = feature.require("n_fft").as_i64();
    config.win_length = feature.require("win_length").as_i64();
    config.hop_length = feature.require("hop_length").as_i64();
    config.num_mel_bins = feature.require("feature_size").as_i64();
    config.preemphasis = feature.require("preemphasis").as_f32();
    config.dither = feature.require("dither").as_f32();
    return config;
}

}  // namespace

std::shared_ptr<const Assets> load_assets(
    const std::filesystem::path & model_root,
    const std::filesystem::path & spec_path) {
    auto result = std::make_shared<Assets>();
    result->resources = engine::model_spec::load_resource_bundle(model_root, spec_path);
    result->model_config = parse_model_config(result->resources);
    result->feature_config = parse_feature_config(result->resources);
    result->model_weights = result->resources.open_tensor_source("weights");
    result->mel_filterbank = result->model_weights->require_f32(
        "preprocessor.fb",
        {result->feature_config.num_mel_bins, result->feature_config.n_fft / 2 + 1});
    result->silence_embedding = result->model_weights->require_f32(
        "sortformer_modules.learnable_sil_emb", {result->model_config.encoder.hidden_size});
    result->frontend = std::make_shared<audio::NemoMelFrontend>(make_frontend(*result));
    return result;
}

std::shared_ptr<ModelWeights> load_weights(
    const Assets & assets,
    const core::ExecutionContext & execution,
    assets::TensorStorageType storage_type,
    size_t context_bytes,
    bool cpu_repack) {
    const auto & source = *assets.model_weights;
    const auto & config = assets.model_config;
    auto result = std::make_shared<ModelWeights>();
    using Repack = core::MatmulWeightStore::Repack;
    result->store = std::make_shared<core::MatmulWeightStore>(
        execution, "Nemotron 3 Diarization weights", context_bytes,
        cpu_repack ? Repack::Supported : Repack::Disabled);
    auto & store = result->store->plain();
    // AMX Q8_0 repacking exceeded the encoder parity bound on Xeon.
    const auto & buffers = result->store->buffer_types();
    const bool has_amx = std::any_of(buffers.begin(), buffers.end(), [](auto * buffer) {
        return std::string_view(ggml_backend_buft_name(buffer)) == "AMX";
    });
    const auto load_linear = [&](const std::string & prefix, int64_t out_features, int64_t in_features, bool use_bias) {
        if (has_amx) {
            return modules::binding::linear_from_source(
                store, source, prefix, storage_type, out_features, in_features, use_bias);
        }
        modules::LinearWeights weights;
        weights.weight = result->store->load_matmul(source, prefix + ".weight", {out_features, in_features}, storage_type);
        if (use_bias) weights.bias = store.load_f32_tensor(source, prefix + ".bias", {out_features});
        return weights;
    };
    const auto hidden = config.encoder.hidden_size;
    const auto intermediate = config.encoder.intermediate_size;
    const auto stacked = config.encoder.feature_size * config.encoder.subsampling_factor;
    result->pre_encode = load_linear("encoder.pre_encode.proj", hidden, stacked, false);
    result->encoder.input_norm = modules::binding::norm_from_source(store, source, "encoder.embed_norm", hidden);
    result->encoder.layers.reserve(static_cast<size_t>(config.encoder.layers));
    for (int64_t index = 0; index < config.encoder.layers; ++index) {
        const std::string prefix = "encoder.layers." + std::to_string(index);
        modules::RopeTransformerEncoderLayerWeights layer;
        layer.norm1 = modules::binding::norm_from_source(store, source, prefix + ".norm1", hidden);
        layer.qkv = load_linear(prefix + ".attn.w_qkv", 3 * hidden, hidden, false);
        layer.attention_output = load_linear(prefix + ".attn.out_proj", hidden, hidden, true);
        layer.norm2 = modules::binding::norm_from_source(store, source, prefix + ".norm2", hidden);
        layer.ffn_in = load_linear(prefix + ".ffn.net.0", intermediate, hidden, true);
        layer.ffn_out = load_linear(prefix + ".ffn.net.3", hidden, intermediate, true);
        result->encoder.layers.push_back(std::move(layer));
    }
    result->encoder.final_norm = modules::binding::norm_from_source(store, source, "encoder.final_norm", hidden);
    result->encoder_projection = load_linear("sortformer_modules.encoder_proj", config.head.hidden_size, hidden, true);
    result->subpixel_upsample.weight = store.load_tensor(
        source, "sortformer_modules.subpixel_upsample.weight", storage_type,
        {config.head.hidden_size * config.head.upsample_factor,
         config.head.hidden_size, config.head.upsample_kernel_size});
    result->subpixel_upsample.bias = store.load_f32_tensor(
        source, "sortformer_modules.subpixel_upsample.bias",
        {config.head.hidden_size * config.head.upsample_factor});
    result->head_hidden = load_linear(
        "sortformer_modules.first_hidden_to_hidden", config.head.hidden_size, config.head.hidden_size, true);
    result->speaker_head = load_linear(
        "sortformer_modules.single_hidden_to_spks", config.num_speakers, config.head.hidden_size, true);
    result->store->upload();
    return result;
}

}  // namespace engine::models::nemotron_3_diar
