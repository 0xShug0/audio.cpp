#include "engine/models/sortformer_diar/assets.h"
#include "engine/framework/modules/speech_encoders/conformer_encoder_runtime.h"
#include "engine/models/sortformer_diar/frontend.h"

#include "engine/framework/model_spec/package.h"
#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/io/json.h"
#include "engine/framework/modules/weight_binding.h"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace engine::models::sortformer_diar {

namespace {

SortformerTransformerLayerWeights load_transformer_layer(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    int64_t layer_index,
    const SortformerModelConfig & config,
    assets::TensorStorageType storage_type) {
    SortformerTransformerLayerWeights layer;
    const auto & encoder = config.tf_encoder;
    const int64_t hidden = encoder.hidden_size;
    const int64_t intermediate = encoder.intermediate_size;
    const std::string prefix = "tf_encoder.layers." + std::to_string(layer_index);

    layer.self_attn_layer_norm = modules::binding::norm_from_source(store, source, prefix + ".self_attn_layer_norm", hidden);
    layer.self_attn_q_proj = modules::binding::linear_from_source(store, source, prefix + ".self_attn.q_proj", storage_type, hidden, hidden, true);
    layer.self_attn_k_proj.weight =
        store.load_tensor(source, prefix + ".self_attn.k_proj.weight", storage_type, {hidden, hidden});
    if (source.has_tensor(prefix + ".self_attn.k_proj.bias")) {
        layer.self_attn_k_proj.bias = store.load_f32_tensor(source, prefix + ".self_attn.k_proj.bias", {hidden});
    }
    layer.self_attn_v_proj = modules::binding::linear_from_source(store, source, prefix + ".self_attn.v_proj", storage_type, hidden, hidden, true);
    layer.self_attn_out_proj = modules::binding::linear_from_source(store, source, prefix + ".self_attn.out_proj", storage_type, hidden, hidden, true);
    layer.final_layer_norm = modules::binding::norm_from_source(store, source, prefix + ".final_layer_norm", hidden);
    layer.fc1 = modules::binding::linear_from_source(store, source, prefix + ".fc1", storage_type, intermediate, hidden, true);
    layer.fc2 = modules::binding::linear_from_source(store, source, prefix + ".fc2", storage_type, hidden, intermediate, true);
    return layer;
}

}  // namespace

std::shared_ptr<const SortformerAssets> load_sortformer_assets(const std::filesystem::path & model_root) {
    auto assets = std::make_shared<SortformerAssets>();
    assets->resources = engine::model_spec::load_resource_bundle(
        model_root,
        engine::model_spec::default_spec_path("sortformer_diar"));
    assets->model_config = parse_sortformer_model_config(assets->resources);
    assets->feature_config = parse_sortformer_feature_config(assets->resources);
    assets->model_weights = assets->resources.open_tensor_source("weights");
    assets->frontend = std::make_shared<audio::NemoMelFrontend>(make_sortformer_frontend(*assets));
    return assets;
}

SortformerModelConfig parse_sortformer_model_config(const assets::ResourceBundle & resources) {
    const auto root = resources.parse_json("config");
    SortformerModelConfig config;
    config.model_type = root.require("model_type").as_string();
    config.variant = root.find("architectures") != nullptr && !root.require("architectures").as_array().empty()
        ? root.require("architectures").as_array().front().as_string()
        : "SortformerOffline";
    config.num_speakers = root.require("num_speakers").as_i64();
    config.pil_weight = root.require("pil_weight").as_f32();
    config.ats_weight = root.require("ats_weight").as_f32();

    const auto & fc = root.require("fc_encoder_config");
    config.fc_encoder.hidden_size = fc.require("hidden_size").as_i64();
    config.fc_encoder.intermediate_size = fc.require("intermediate_size").as_i64();
    config.fc_encoder.num_attention_heads = fc.require("num_attention_heads").as_i64();
    config.fc_encoder.num_hidden_layers = fc.require("num_hidden_layers").as_i64();
    config.fc_encoder.num_key_value_heads = fc.require("num_key_value_heads").as_i64();
    config.fc_encoder.num_mel_bins = fc.require("num_mel_bins").as_i64();
    config.fc_encoder.max_position_embeddings = fc.require("max_position_embeddings").as_i64();
    config.fc_encoder.conv_kernel_size = fc.require("conv_kernel_size").as_i64();
    config.fc_encoder.subsampling_factor = fc.require("subsampling_factor").as_i64();
    config.fc_encoder.subsampling_conv_channels = fc.require("subsampling_conv_channels").as_i64();
    config.fc_encoder.subsampling_conv_kernel_size = fc.require("subsampling_conv_kernel_size").as_i64();
    config.fc_encoder.subsampling_conv_stride = fc.require("subsampling_conv_stride").as_i64();
    config.fc_encoder.attention_bias = fc.require("attention_bias").as_bool();
    config.fc_encoder.scale_input = fc.require("scale_input").as_bool();
    config.fc_encoder.hidden_act = fc.require("hidden_act").as_string();

    const auto & tf = root.require("tf_encoder_config");
    config.tf_encoder.hidden_size = tf.require("d_model").as_i64();
    config.tf_encoder.intermediate_size = tf.require("encoder_ffn_dim").as_i64();
    config.tf_encoder.num_attention_heads = tf.require("encoder_attention_heads").as_i64();
    config.tf_encoder.num_hidden_layers = tf.require("encoder_layers").as_i64();
    config.tf_encoder.max_source_positions = tf.require("max_source_positions").as_i64();
    config.tf_encoder.layer_norm_eps = tf.require("layer_norm_eps").as_f32();
    config.tf_encoder.activation_function = tf.require("activation_function").as_string();

    const auto & modules = root.require("modules_config");
    config.modules.num_speakers = modules.require("num_speakers").as_i64();
    config.modules.fc_d_model = modules.require("fc_d_model").as_i64();
    config.modules.tf_d_model = modules.require("tf_d_model").as_i64();
    config.modules.subsampling_factor = modules.require("subsampling_factor").as_i64();
    config.modules.dropout_rate = modules.require("dropout_rate").as_f32();

    return config;
}

SortformerFeatureExtractorConfig parse_sortformer_feature_config(const assets::ResourceBundle & resources) {
    const auto root = resources.parse_json("processor");
    const auto & feature = root.require("feature_extractor");
    SortformerFeatureExtractorConfig config;
    config.sample_rate = feature.require("sampling_rate").as_i64();
    config.n_fft = feature.require("n_fft").as_i64();
    config.win_length = feature.require("win_length").as_i64();
    config.hop_length = feature.require("hop_length").as_i64();
    config.num_mel_bins = feature.require("feature_size").as_i64();
    config.preemphasis = feature.require("preemphasis").as_f32();
    config.return_attention_mask = feature.require("return_attention_mask").as_bool();
    return config;
}

std::shared_ptr<SortformerDiarWeights> load_sortformer_diar_weights(
    const SortformerAssets & assets,
    ggml_backend_t backend,
    core::BackendType backend_type,
    assets::TensorStorageType matmul_storage_type,
    assets::TensorStorageType conv_storage_type,
    size_t weight_context_bytes) {
    if (assets.model_weights == nullptr) {
        throw std::runtime_error("Sortformer tensor source must not be null");
    }
    const auto & tensor_source = *assets.model_weights;
    const auto & config = assets.model_config;
    auto weights = std::make_shared<SortformerDiarWeights>();
    weights->store = std::make_shared<core::BackendWeightStore>(
        backend,
        backend_type,
        "sortformer diar weights",
        weight_context_bytes);

    const auto & fc = config.fc_encoder;
    modules::binding::depthwise_subsampling_from_source(*weights->store, tensor_source, weights->subsampling,
        "fc_encoder.subsampling.layers.0",
        {{"fc_encoder.subsampling.layers.2", "fc_encoder.subsampling.layers.3"},
         {"fc_encoder.subsampling.layers.5", "fc_encoder.subsampling.layers.6"}},
        fc.subsampling_conv_channels, fc.subsampling_conv_kernel_size, conv_storage_type);
    const int64_t reduced_mels = fc.num_mel_bins / fc.subsampling_factor;
    weights->subsampling.projection = modules::binding::linear_from_source(
        *weights->store,
        tensor_source,
        "fc_encoder.subsampling.linear",
        matmul_storage_type,
        fc.hidden_size,
        fc.subsampling_conv_channels * reduced_mels,
        true);

    weights->conformer_layers.resize(static_cast<size_t>(fc.num_hidden_layers));
    const modules::binding::RelativeConformerNames names{
        ".norm_feed_forward1", ".norm_self_att", ".norm_feed_forward2", ".feed_forward1", ".feed_forward2",
        ".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj", ".self_attn.o_proj",
        ".self_attn.relative_k_proj", ".self_attn.bias_u", ".self_attn.bias_v",
        ".conv.pointwise_conv1", ".conv.depthwise_conv", ".conv.norm", ".conv.pointwise_conv2"};
    for (int64_t i = 0; i < fc.num_hidden_layers; ++i) {
        weights->conformer_layers[static_cast<size_t>(i)] =
            modules::binding::relative_conformer_from_source(
            *weights->store, tensor_source, "fc_encoder.layers." + std::to_string(i), names,
            config.fc_encoder.hidden_size, config.fc_encoder.num_attention_heads,
            config.fc_encoder.intermediate_size, config.fc_encoder.conv_kernel_size,
            matmul_storage_type, conv_storage_type);
    }

    const auto & tf = config.tf_encoder;
    weights->transformer_layers.resize(static_cast<size_t>(tf.num_hidden_layers));
    for (int64_t i = 0; i < tf.num_hidden_layers; ++i) {
        weights->transformer_layers[static_cast<size_t>(i)] =
            load_transformer_layer(*weights->store, tensor_source, i, config, matmul_storage_type);
    }

    weights->head.encoder_proj = modules::binding::linear_from_source(
        *weights->store,
        tensor_source,
        "sortformer_modules.encoder_proj",
        matmul_storage_type,
        config.modules.tf_d_model,
        config.modules.fc_d_model,
        true);
    weights->head.first_hidden_to_hidden = modules::binding::linear_from_source(
        *weights->store,
        tensor_source,
        "sortformer_modules.first_hidden_to_hidden",
        matmul_storage_type,
        config.modules.tf_d_model,
        config.modules.tf_d_model,
        true);
    weights->head.single_hidden_to_spks = modules::binding::linear_from_source(
        *weights->store,
        tensor_source,
        "sortformer_modules.single_hidden_to_spks",
        matmul_storage_type,
        config.modules.num_speakers,
        config.modules.tf_d_model,
        true);
    weights->store->upload();
    return weights;
}

}  // namespace engine::models::sortformer_diar
