#include "engine/community_models/sortformer_diar/weights.h"
#include "engine/framework/modules/speech_encoders/conformer_encoder_runtime.h"

#include "engine/framework/modules/weight_binding.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::community_models::sortformer_diar {

namespace {

namespace modules = engine::modules;

SortformerV2TransformerLayerWeights load_transformer_layer(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    int64_t index,
    const SortformerV2ModelConfig & config,
    assets::TensorStorageType storage_type) {
    SortformerV2TransformerLayerWeights layer;
    const auto & transformer = config.tf_encoder;
    const std::string prefix = "tf.blocks." + std::to_string(index);
    const int64_t hidden = transformer.hidden_size;
    const int64_t intermediate = transformer.intermediate_size;
    layer.self_attn_layer_norm = modules::binding::norm_from_source(store, source, prefix + ".norm_1", hidden);
    layer.self_attn_q_proj = modules::binding::linear_from_source(store, source, prefix + ".attn.q", storage_type, hidden, hidden, true);
    layer.self_attn_k_proj = modules::binding::linear_from_source(store, source, prefix + ".attn.k", storage_type, hidden, hidden, true);
    layer.self_attn_v_proj = modules::binding::linear_from_source(store, source, prefix + ".attn.v", storage_type, hidden, hidden, true);
    layer.self_attn_out_proj = modules::binding::linear_from_source(store, source, prefix + ".attn.out", storage_type, hidden, hidden, true);
    layer.final_layer_norm = modules::binding::norm_from_source(store, source, prefix + ".norm_2", hidden);
    layer.fc1 = modules::binding::linear_from_source(store, source, prefix + ".ff.in", storage_type, intermediate, hidden, true);
    layer.fc2 = modules::binding::linear_from_source(store, source, prefix + ".ff.out", storage_type, hidden, intermediate, true);
    return layer;
}

}  // namespace

std::shared_ptr<const SortformerV2Weights> load_sortformer_v2_weights(
    const SortformerV2Assets & assets,
    ggml_backend_t backend,
    core::BackendType backend_type,
    assets::TensorStorageType matmul_storage_type,
    assets::TensorStorageType conv_storage_type,
    size_t weight_context_bytes) {
    if (assets.model_weights == nullptr) {
        throw std::runtime_error("Sortformer v2 tensor source must not be null");
    }
    const auto & source = *assets.model_weights;
    const auto & config = assets.model_config;
    auto weights = std::make_shared<SortformerV2Weights>();
    weights->store = std::make_shared<core::BackendWeightStore>(
        backend, backend_type, "sortformer v2.1 weights", weight_context_bytes);

    const auto & encoder = config.fc_encoder;
    modules::binding::depthwise_subsampling_from_source(*weights->store, source, weights->subsampling,
        "enc.pre_encode.conv.0",
        {{"enc.pre_encode.conv.2", "enc.pre_encode.conv.3"},
         {"enc.pre_encode.conv.5", "enc.pre_encode.conv.6"}},
        encoder.subsampling_conv_channels, encoder.subsampling_conv_kernel_size, conv_storage_type);
    const int64_t reduced_mels = encoder.num_mel_bins / encoder.subsampling_factor;
    weights->subsampling.projection = modules::binding::linear_from_source(
        *weights->store, source, "enc.pre_encode.out", matmul_storage_type,
        encoder.hidden_size, encoder.subsampling_conv_channels * reduced_mels, true);

    weights->conformer_layers.reserve(static_cast<size_t>(encoder.num_hidden_layers));
    const modules::binding::RelativeConformerNames names{
        ".norm_ff1", ".norm_attn", ".norm_ff2", ".ff1", ".ff2",
        ".attn.linear_q", ".attn.linear_k", ".attn.linear_v", ".attn.linear_out",
        ".attn.linear_pos", ".attn.pos_bias_u", ".attn.pos_bias_v",
        ".conv.pointwise1", ".conv.depthwise", ".conv.bn", ".conv.pointwise2"};
    for (int64_t i = 0; i < encoder.num_hidden_layers; ++i) {
        weights->conformer_layers.push_back(
            modules::binding::relative_conformer_from_source(
            *weights->store, source, "enc.blocks." + std::to_string(i), names,
            config.fc_encoder.hidden_size, config.fc_encoder.num_attention_heads,
            config.fc_encoder.intermediate_size, config.fc_encoder.conv_kernel_size,
            matmul_storage_type, conv_storage_type));
    }

    const auto & transformer = config.tf_encoder;
    weights->transformer_layers.reserve(static_cast<size_t>(transformer.num_hidden_layers));
    for (int64_t i = 0; i < transformer.num_hidden_layers; ++i) {
        weights->transformer_layers.push_back(
            load_transformer_layer(*weights->store, source, i, config, matmul_storage_type));
    }

    weights->head.encoder_proj = modules::binding::linear_from_source(
        *weights->store, source, "diar.encoder_proj", matmul_storage_type,
        config.modules.tf_d_model, config.modules.fc_d_model, true);
    weights->head.first_hidden_to_hidden = modules::binding::linear_from_source(
        *weights->store, source, "diar.fc1", matmul_storage_type,
        config.modules.tf_d_model, config.modules.tf_d_model, true);
    weights->head.single_hidden_to_spks = modules::binding::linear_from_source(
        *weights->store, source, "diar.single_spk_head", matmul_storage_type,
        config.modules.num_speakers, config.modules.tf_d_model, true);
    weights->store->upload();
    return weights;
}

}  // namespace engine::community_models::sortformer_diar
