#include "engine/models/hviske_asr/weights.h"
#include "engine/framework/modules/speech_encoders/conformer_encoder_runtime.h"

#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/weight_binding.h"

#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::models::hviske_asr {
namespace {

using Clock = std::chrono::steady_clock;

namespace binding = engine::modules::binding;

HviskeConformerWeights load_encoder_weights(
    engine::core::BackendWeightStore & store,
    const engine::assets::TensorSource & source,
    const HviskeConfig & config,
    engine::assets::TensorStorageType matmul_storage_type,
    engine::assets::TensorStorageType conv_storage_type) {
    HviskeConformerWeights encoder;
    const int64_t channels = config.encoder.subsampling_conv_channels;
    modules::binding::depthwise_subsampling_from_source(store, source, encoder.subsampling,
        "encoder.pre_encode.conv.0",
        {{"encoder.pre_encode.conv.2", "encoder.pre_encode.conv.3"},
         {"encoder.pre_encode.conv.5", "encoder.pre_encode.conv.6"}},
        channels, 3, conv_storage_type);
    encoder.subsampling.projection = binding::linear_from_source(
        store,
        source,
        "encoder.pre_encode.out",
        matmul_storage_type,
        config.encoder.hidden_size,
        channels * (config.encoder.feat_in / config.encoder.subsampling_factor),
        true);
    encoder.layers.reserve(static_cast<size_t>(config.encoder.layers));
    const modules::binding::RelativeConformerNames names{
        ".norm_feed_forward1", ".norm_self_att", ".norm_feed_forward2", ".feed_forward1", ".feed_forward2",
        ".self_attn.linear_q", ".self_attn.linear_k", ".self_attn.linear_v", ".self_attn.linear_out",
        ".self_attn.linear_pos", ".self_attn.pos_bias_u", ".self_attn.pos_bias_v",
        ".conv.pointwise_conv1", ".conv.depthwise_conv", ".conv.batch_norm", ".conv.pointwise_conv2"};
    for (int64_t i = 0; i < config.encoder.layers; ++i) {
        encoder.layers.push_back(modules::binding::relative_conformer_from_source(
            store, source, "encoder.layers." + std::to_string(i), names,
            config.encoder.hidden_size, config.encoder.heads, config.encoder.intermediate_size, config.encoder.conv_kernel,
            matmul_storage_type, conv_storage_type));
    }
    encoder.encoder_projector = binding::linear_from_source(
        store,
        source,
        "encoder_decoder_proj",
        matmul_storage_type,
        config.decoder.hidden_size,
        config.encoder.hidden_size,
        true);
    return encoder;
}

engine::modules::AttentionWeights load_decoder_attention(
    engine::core::BackendWeightStore & store,
    const engine::assets::TensorSource & source,
    const std::string & prefix,
    engine::assets::TensorStorageType storage_type,
    int64_t hidden) {
    engine::modules::AttentionWeights weights;
    weights.q_weight = store.load_tensor(source, prefix + ".query_net.weight", storage_type, {hidden, hidden});
    weights.q_bias = store.load_f32_tensor(source, prefix + ".query_net.bias", {hidden});
    weights.k_weight = store.load_tensor(source, prefix + ".key_net.weight", storage_type, {hidden, hidden});
    weights.k_bias = store.load_f32_tensor(source, prefix + ".key_net.bias", {hidden});
    weights.v_weight = store.load_tensor(source, prefix + ".value_net.weight", storage_type, {hidden, hidden});
    weights.v_bias = store.load_f32_tensor(source, prefix + ".value_net.bias", {hidden});
    weights.out_weight = store.load_tensor(source, prefix + ".out_projection.weight", storage_type, {hidden, hidden});
    weights.out_bias = store.load_f32_tensor(source, prefix + ".out_projection.bias", {hidden});
    return weights;
}

HviskeDecoderLayerWeights load_decoder_layer(
    engine::core::BackendWeightStore & store,
    const engine::assets::TensorSource & source,
    const HviskeConfig & config,
    int64_t layer_index,
    engine::assets::TensorStorageType storage_type) {
    const std::string prefix = "transf_decoder._decoder.layers." + std::to_string(layer_index);
    const int64_t hidden = config.decoder.hidden_size;
    HviskeDecoderLayerWeights layer;
    layer.self_norm = binding::norm_from_source(store, source, prefix + ".layer_norm_1", hidden);
    layer.self_attn = load_decoder_attention(store, source, prefix + ".first_sub_layer", storage_type, hidden);
    layer.cross_norm = binding::norm_from_source(store, source, prefix + ".layer_norm_2", hidden);
    layer.cross_attn = load_decoder_attention(store, source, prefix + ".second_sub_layer", storage_type, hidden);
    layer.ff_norm = binding::norm_from_source(store, source, prefix + ".layer_norm_3", hidden);
    layer.ff_in = binding::linear_from_source(store, source, prefix + ".third_sub_layer.dense_in", storage_type, config.decoder.intermediate_size, hidden, true);
    layer.ff_out = binding::linear_from_source(store, source, prefix + ".third_sub_layer.dense_out", storage_type, hidden, config.decoder.intermediate_size, true);
    return layer;
}

HviskeDecoderWeights load_decoder_weights(
    engine::core::BackendWeightStore & store,
    const engine::assets::TensorSource & source,
    const HviskeConfig & config,
    engine::assets::TensorStorageType storage_type) {
    HviskeDecoderWeights decoder;
    decoder.token_embedding = store.load_tensor(source, "transf_decoder._embedding.token_embedding.weight", storage_type, {config.decoder.vocab_size, config.decoder.hidden_size});
    decoder.position_embedding = store.load_tensor(source, "transf_decoder._embedding.position_embedding.pos_enc", storage_type, {config.decoder.max_sequence_length, config.decoder.hidden_size});
    decoder.embedding_norm = binding::norm_from_source(store, source, "transf_decoder._embedding.layer_norm", config.decoder.hidden_size);
    decoder.layers.reserve(static_cast<size_t>(config.decoder.layers));
    for (int64_t i = 0; i < config.decoder.layers; ++i) {
        decoder.layers.push_back(load_decoder_layer(store, source, config, i, storage_type));
    }
    decoder.final_norm = binding::norm_from_source(store, source, "transf_decoder._decoder.final_layer_norm", config.decoder.hidden_size);
    decoder.classifier = binding::linear_from_source(
        store,
        source,
        "log_softmax.mlp.layer0",
        storage_type,
        config.decoder.vocab_size,
        config.decoder.hidden_size,
        true);
    return decoder;
}

}  // namespace

std::shared_ptr<const HviskeWeights> load_hviske_weights(
    const HviskeASRAssets & assets,
    ggml_backend_t backend,
    engine::core::BackendType backend_type,
    engine::assets::TensorStorageType matmul_storage_type,
    engine::assets::TensorStorageType conv_storage_type,
    size_t weight_context_bytes) {
    if (assets.model_weights == nullptr) {
        throw std::runtime_error("Hviske ASR tensor source must not be null");
    }
    const auto load_start = Clock::now();
    auto weights = std::make_shared<HviskeWeights>();
    weights->store = std::make_shared<engine::core::BackendWeightStore>(
        backend,
        backend_type,
        "hviske_asr.weights",
        weight_context_bytes);
    weights->encoder = load_encoder_weights(
        *weights->store,
        *assets.model_weights,
        assets.config,
        matmul_storage_type,
        conv_storage_type);
    weights->decoder = load_decoder_weights(
        *weights->store,
        *assets.model_weights,
        assets.config,
        matmul_storage_type);
    const auto upload_start = Clock::now();
    weights->store->upload();
    engine::debug::timing_log_scalar("hviske_asr.weights.upload_ms", engine::debug::elapsed_ms(upload_start, Clock::now()));
    engine::debug::timing_log_scalar("hviske_asr.weights.load_total_ms", engine::debug::elapsed_ms(load_start, Clock::now()));
    assets.model_weights->release_storage();
    return weights;
}

}  // namespace engine::models::hviske_asr
