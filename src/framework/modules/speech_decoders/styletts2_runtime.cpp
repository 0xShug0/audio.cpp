#include "engine/framework/modules/speech_decoders/styletts2_runtime.h"
#include "engine/framework/modules/weight_binding.h"

#include "engine/framework/audio/dsp.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/structural_modules.h"

#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/conditioning_modules.h"
#include "engine/framework/modules/streaming_conv_modules.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace engine::modules {
namespace {

struct ProjectionStorage {
    assets::TensorStorageType matrix;
    assets::TensorStorageType bias;
};

// Add epsilon after rounding the squared norm to float, including for transposed kernels.
constexpr float weight_norm_epsilon = 1.0e-12f;

assets::TensorStorageType vector_storage_type(assets::TensorStorageType storage_type) {
    if (storage_type == assets::TensorStorageType::Q4_0 || storage_type == assets::TensorStorageType::Q4_1 ||
        storage_type == assets::TensorStorageType::Q5_0 || storage_type == assets::TensorStorageType::Q5_1 ||
        storage_type == assets::TensorStorageType::Q8_0) {
        return assets::TensorStorageType::F32;
    }
    return storage_type;
}

// The generic norm bindings materialize F32. These checkpoints retain native storage.
NormWeights load_native_norm(core::BackendWeightStore & store, const assets::TensorSource & source,
                             const std::string & prefix, int64_t channels, bool gamma_beta = false) {
    constexpr auto native = assets::TensorStorageType::Native;
    return {store.load_tensor(source, prefix + (gamma_beta ? ".gamma" : ".weight"), native, {channels}),
            store.load_tensor(source, prefix + (gamma_beta ? ".beta" : ".bias"), native, {channels})};
}

StyleTts2Weights::Conv1d load_conv1d(core::BackendWeightStore & store, const assets::TensorSource & source,
                                     const std::string & prefix, Conv1dConfig config, assets::TensorStorageType storage,
                                     bool weight_norm = true) {
    const auto in = config.in_channels;
    const auto out = config.out_channels;
    const auto kernel = config.kernel_size;
    Conv1dWeights weights;
    if (weight_norm) {
        weights.weight = store.make_from_f32(
            core::TensorShape::from_dims({out, in, kernel}), storage,
            binding::fold_conv1d_weight_norm_from_source(source, prefix, out, in, kernel, weight_norm_epsilon));
        if (config.use_bias)
            weights.bias = store.load_f32_tensor(source, prefix + ".bias", {out});
    } else {
        weights = binding::conv1d_from_source(store, source, prefix, storage, out, in, kernel, config.use_bias);
    }
    return {weights, in, out, kernel, config.stride, config.padding, config.dilation, config.use_bias};
}

StyleTts2Weights::Upsample load_weight_norm_conv_transpose1d(core::BackendWeightStore & store,
                                                             const assets::TensorSource & source,
                                                             const std::string & prefix, int64_t in_channels,
                                                             int64_t out_channels, int64_t kernel, int64_t stride,
                                                             int64_t padding, int64_t output_padding, int64_t groups,
                                                             bool use_bias, assets::TensorStorageType storage_type) {
    const int64_t grouped_out_channels = out_channels / groups;
    StyleTts2Weights::Upsample conv;
    conv.config = {in_channels, out_channels, kernel, static_cast<int>(stride), 0, 1, use_bias};
    conv.padding = padding;
    conv.output_padding = output_padding;
    conv.groups = groups;
    const auto normalized = binding::fold_conv1d_weight_norm_from_source(
        source, prefix, in_channels, grouped_out_channels, kernel, weight_norm_epsilon);
    conv.weights.weight = store.make_from_f32(core::TensorShape::from_dims({in_channels, grouped_out_channels, kernel}),
                                              storage_type, normalized);
    std::vector<float> bias_values;
    if (use_bias) {
        bias_values = source.require_f32(prefix + ".bias", {groups == in_channels ? in_channels : out_channels});
        conv.weights.bias =
            store.load_f32_tensor(source, prefix + ".bias", {groups == in_channels ? in_channels : out_channels});
    }
    if (groups == in_channels && in_channels == out_channels && grouped_out_channels == 1) {
        // Depthwise convolution reads taps in the opposite order to transposed convolution.
        std::vector<float> reversed = normalized;
        for (int64_t channel = 0; channel < in_channels; ++channel) {
            auto begin = reversed.begin() + channel * kernel;
            std::reverse(begin, begin + kernel);
        }
        conv.depthwise_weight = store.make_from_f32(core::TensorShape::from_dims({in_channels, 1, 1, kernel}),
                                                    storage_type, std::move(reversed));
    }
    if (groups == 1 && output_padding == 0 && kernel == stride * 2 && padding > 0 && padding < stride) {
        auto phase_conv = std::make_shared<StyleTts2Weights::Conv1d>(
            StyleTts2Weights::Conv1d{{}, in_channels, out_channels * stride, 3, 1, 1, 1, use_bias});
        std::vector<float> phase_weight(
            static_cast<size_t>(phase_conv->out_channels * phase_conv->in_channels * phase_conv->kernel), 0.0f);
        std::vector<float> phase_bias;
        if (use_bias) {
            phase_bias.assign(static_cast<size_t>(phase_conv->out_channels), 0.0f);
        }
        auto source_weight = [&](int64_t in_channel, int64_t out_channel, int64_t kernel_index) -> float {
            const size_t offset =
                static_cast<size_t>((in_channel * out_channels + out_channel) * kernel + kernel_index);
            return normalized[offset];
        };
        auto target_weight = [&](int64_t phase_channel, int64_t in_channel, int64_t kernel_index) -> float & {
            const size_t offset = static_cast<size_t>(
                (phase_channel * phase_conv->in_channels + in_channel) * phase_conv->kernel + kernel_index);
            return phase_weight[offset];
        };
        const int64_t split_phase = stride - padding;
        for (int64_t out_channel = 0; out_channel < out_channels; ++out_channel) {
            for (int64_t phase = 0; phase < stride; ++phase) {
                const int64_t phase_channel = out_channel * stride + phase;
                if (use_bias) {
                    phase_bias[static_cast<size_t>(phase_channel)] = bias_values[static_cast<size_t>(out_channel)];
                }
                for (int64_t in_channel = 0; in_channel < in_channels; ++in_channel) {
                    const int64_t center_kernel = padding + phase;
                    target_weight(phase_channel, in_channel, 1) = source_weight(in_channel, out_channel, center_kernel);
                    if (phase < split_phase) {
                        const int64_t previous_kernel = stride + padding + phase;
                        target_weight(phase_channel, in_channel, 0) =
                            source_weight(in_channel, out_channel, previous_kernel);
                    } else {
                        const int64_t next_kernel = phase + padding - stride;
                        target_weight(phase_channel, in_channel, 2) =
                            source_weight(in_channel, out_channel, next_kernel);
                    }
                }
            }
        }
        phase_conv->weight = store.make_from_f32(
            core::TensorShape::from_dims({phase_conv->out_channels, phase_conv->in_channels, phase_conv->kernel}),
            storage_type, std::move(phase_weight));
        if (use_bias) {
            phase_conv->bias = store.make_from_f32(core::TensorShape::from_dims({phase_conv->out_channels}),
                                                   assets::TensorStorageType::F32, std::move(phase_bias));
        }
        conv.phase_shuffle_conv = std::move(phase_conv);
    }
    return conv;
}

StyleTts2Weights::StyleAffine load_style_affine(core::BackendWeightStore & store, const assets::TensorSource & source,
                                                const std::string & prefix, int64_t channels,
                                                ProjectionStorage storage_type) {
    return {binding::linear_from_source(store, source, prefix + ".fc", storage_type.matrix, storage_type.bias,
                                        binding::linear_config(128, channels * 2, true))};
}

StyleTts2Weights::AlbertLayerWeights load_albert_layer(core::BackendWeightStore & store,
                                                       const assets::TensorSource & source, const std::string & prefix,
                                                       int64_t hidden, int64_t intermediate,
                                                       ProjectionStorage storage) {
    StyleTts2Weights::AlbertLayerWeights layer;
    const auto projection = binding::linear_config(hidden, hidden, true);
    const auto attention = prefix + ".attention.";
    layer.attention.query =
        binding::linear_from_source(store, source, attention + "query", storage.matrix, storage.bias, projection);
    layer.attention.key =
        binding::linear_from_source(store, source, attention + "key", storage.matrix, storage.bias, projection);
    layer.attention.value =
        binding::linear_from_source(store, source, attention + "value", storage.matrix, storage.bias, projection);
    layer.attention.dense =
        binding::linear_from_source(store, source, attention + "dense", storage.matrix, storage.bias, projection);
    layer.attention.layer_norm = load_native_norm(store, source, attention + "LayerNorm", hidden);
    layer.ffn = binding::linear_from_source(store, source, prefix + ".ffn", storage.matrix, storage.bias,
                                            binding::linear_config(hidden, intermediate, true));
    layer.ffn_output = binding::linear_from_source(store, source, prefix + ".ffn_output", storage.matrix, storage.bias,
                                                   binding::linear_config(intermediate, hidden, true));
    layer.full_layer_layer_norm = load_native_norm(store, source, prefix + ".full_layer_layer_norm", hidden);
    return layer;
}

StyleTts2Weights::TextEncoderBlockWeights load_text_encoder_block(core::BackendWeightStore & store,
                                                                  const assets::TensorSource & source,
                                                                  int64_t block_index,
                                                                  assets::TensorStorageType conv_storage_type) {
    const std::string prefix = "text_encoder.cnn." + std::to_string(block_index);
    StyleTts2Weights::TextEncoderBlockWeights block;
    block.conv = load_conv1d(store, source, prefix + ".0", {512, 512, 5, 1, 2, 1, true}, conv_storage_type);
    block.layer_norm = load_native_norm(store, source, prefix + ".1", 512, true);
    return block;
}

StyleTts2Weights::AdainResBlock1dWeights
load_adain_resblock(core::BackendWeightStore & store, const assets::TensorSource & source, const std::string & prefix,
                    int64_t dim_in, int64_t dim_out, bool upsample, ProjectionStorage projections,
                    assets::TensorStorageType conv_storage_type) {
    StyleTts2Weights::AdainResBlock1dWeights block;
    block.learned_sc = dim_in != dim_out;

    block.upsample = upsample;
    block.conv1 = load_conv1d(store, source, prefix + ".conv1", {dim_in, dim_out, 3, 1, 1, 1, true}, conv_storage_type);
    block.conv2 =
        load_conv1d(store, source, prefix + ".conv2", {dim_out, dim_out, 3, 1, 1, 1, true}, conv_storage_type);
    block.norm1 = load_style_affine(store, source, prefix + ".norm1", dim_in, projections);
    block.norm2 = load_style_affine(store, source, prefix + ".norm2", dim_out, projections);
    if (block.learned_sc) {
        block.conv1x1 =
            load_conv1d(store, source, prefix + ".conv1x1", {dim_in, dim_out, 1, 1, 0, 1, false}, conv_storage_type);
    }
    if (block.upsample) {
        block.pool = load_weight_norm_conv_transpose1d(store, source, prefix + ".pool", dim_in, dim_in, 3, 2, 1, 1,
                                                       dim_in, true, conv_storage_type);
    }
    return block;
}

StyleTts2Weights::GeneratorResBlockWeights
load_generator_resblock(core::BackendWeightStore & store, const assets::TensorSource & source,
                        const std::string & prefix, int64_t channels, int64_t kernel,
                        const std::vector<int64_t> & dilations, ProjectionStorage projections,
                        assets::TensorStorageType conv_storage_type) {
    StyleTts2Weights::GeneratorResBlockWeights block;
    for (size_t i = 0; i < dilations.size(); ++i) {
        block.convs1.push_back(
            load_conv1d(store, source, prefix + ".convs1." + std::to_string(i),
                        {channels, channels, kernel, 1, static_cast<int>((kernel * dilations[i] - dilations[i]) / 2),
                         static_cast<int>(dilations[i]), true},
                        conv_storage_type));
        block.convs2.push_back(load_conv1d(store, source, prefix + ".convs2." + std::to_string(i),
                                           {channels, channels, kernel, 1, static_cast<int>((kernel - 1) / 2), 1, true},
                                           conv_storage_type));
        block.adain1.push_back(
            load_style_affine(store, source, prefix + ".adain1." + std::to_string(i), channels, projections));
        block.adain2.push_back(
            load_style_affine(store, source, prefix + ".adain2." + std::to_string(i), channels, projections));
        block.alpha1.push_back(store.load_tensor(source, prefix + ".alpha1." + std::to_string(i),
                                                 assets::TensorStorageType::Native, {1, channels, 1}));
        block.alpha2.push_back(store.load_tensor(source, prefix + ".alpha2." + std::to_string(i),
                                                 assets::TensorStorageType::Native, {1, channels, 1}));
    }
    return block;
}

} // namespace
StyleTts2Config parse_styletts2_config(const io::json::Value & root) {
    StyleTts2Config config;
    if (const auto * v = root.find("n_token"))
        config.n_token = v->as_i64();
    if (const auto * v = root.find("hidden_dim"))
        config.hidden_dim = v->as_i64();
    if (const auto * v = root.find("style_dim"))
        config.style_dim = v->as_i64();
    if (const auto * v = root.find("n_layer"))
        config.n_layer = v->as_i64();
    if (const auto * v = root.find("max_dur"))
        config.max_dur = v->as_i64();

    // Validate optional checkpoint metadata even where the architecture fixes the dimensions.
    if (const auto * v = root.find("n_mels"))
        (void)v->as_i64();
    if (const auto * v = root.find("text_encoder_kernel_size"))
        (void)v->as_i64();

    if (const auto * plbert = root.find("plbert")) {
        if (const auto * v = plbert->find("hidden_size"))
            config.plbert_hidden_size = v->as_i64();
        if (const auto * v = plbert->find("num_attention_heads"))
            config.plbert_num_attention_heads = v->as_i64();
        if (const auto * v = plbert->find("intermediate_size"))
            config.plbert_intermediate_size = v->as_i64();
        if (const auto * v = plbert->find("max_position_embeddings"))
            config.plbert_max_position_embeddings = v->as_i64();
        if (const auto * v = plbert->find("num_hidden_layers"))
            config.plbert_num_hidden_layers = v->as_i64();
    }

    if (const auto * istftnet = root.find("istftnet")) {
        if (const auto * v = istftnet->find("gen_istft_n_fft"))
            config.gen_istft_n_fft = v->as_i64();
        if (const auto * v = istftnet->find("gen_istft_hop_size"))
            config.gen_istft_hop_size = v->as_i64();
        for (const auto * key : {"upsample_rates", "upsample_kernel_sizes"}) {
            if (const auto * values = istftnet->find(key)) {
                for (const auto & value : values->as_array())
                    (void)value.as_i64();
            }
        }
        if (const auto * v = istftnet->find("resblock_kernel_sizes")) {
            config.resblock_kernel_sizes = io::json::number_array_as<int64_t>(*v);
        }
        if (const auto * v = istftnet->find("upsample_initial_channel"))
            (void)v->as_i64();
    }
    return config;
}

void bind_styletts2_weights(StyleTts2Weights & weights, const StyleTts2Config & config,
                            const assets::TensorSource & source, assets::TensorStorageType matrix,
                            assets::TensorStorageType conv_storage_type) {
    const ProjectionStorage projections{matrix, config.native_bias_f32 && matrix == assets::TensorStorageType::Native
                                                    ? assets::TensorStorageType::F32
                                                    : vector_storage_type(matrix)};
    weights.n_token = config.n_token;
    weights.hidden_dim = config.hidden_dim;
    weights.style_dim = config.style_dim;
    weights.n_layer = config.n_layer;
    weights.max_dur = config.max_dur;
    weights.context_length = config.plbert_max_position_embeddings;
    weights.max_output_tokens = weights.context_length * weights.max_dur;
    weights.bert.hidden_size = config.plbert_hidden_size;
    weights.bert.intermediate_size = config.plbert_intermediate_size;
    weights.bert.num_hidden_layers = config.plbert_num_hidden_layers;
    weights.bert.num_attention_heads = config.plbert_num_attention_heads;
    weights.decoder.generator.gen_istft_n_fft = config.gen_istft_n_fft;
    weights.decoder.generator.gen_istft_hop_size = config.gen_istft_hop_size;

    auto & store = *weights.store;

    auto & bert = weights.bert;
    auto & emb = bert.embeddings;
    emb.word_embeddings =
        store.load_tensor(source, "bert.embeddings.word_embeddings.weight", matrix, {weights.n_token, emb.width});
    emb.position_embeddings = store.load_tensor(source, "bert.embeddings.position_embeddings.weight", matrix,
                                                {weights.context_length, emb.width});
    emb.token_type_embeddings =
        store.load_tensor(source, "bert.embeddings.token_type_embeddings.weight", matrix, {2, emb.width});
    emb.layer_norm = load_native_norm(store, source, "bert.embeddings.LayerNorm", emb.width);
    bert.embedding_hidden_mapping_in =
        binding::linear_from_source(store, source, "bert.encoder.embedding_hidden_mapping_in", matrix, projections.bias,
                                    binding::linear_config(emb.width, bert.hidden_size, true));
    bert.shared_layer = load_albert_layer(store, source, "bert.encoder.albert_layer_groups.0.albert_layers.0",
                                          bert.hidden_size, bert.intermediate_size, projections);
    if (config.load_pooler)
        bert.pooler = binding::linear_from_source(store, source, "bert.pooler", matrix, projections.bias,
                                                  binding::linear_config(bert.hidden_size, bert.hidden_size, true));
    weights.bert_encoder =
        binding::linear_from_source(store, source, "bert_encoder", matrix, projections.bias,
                                    binding::linear_config(bert.hidden_size, weights.hidden_dim, true));

    for (int64_t i = 0; i < weights.n_layer; ++i) {
        weights.text_encoder.cnn.push_back(load_text_encoder_block(store, source, i, conv_storage_type));
    }
    weights.text_encoder.embedding =
        store.load_tensor(source, "text_encoder.embedding.weight", matrix, {weights.n_token, weights.hidden_dim});
    weights.text_encoder.lstm = binding::bidirectional_lstm_with_combined_bias_from_source(
        store, source, "text_encoder.lstm", weights.hidden_dim, weights.hidden_dim / 2, matrix, projections.bias);

    const std::string predictor_duration_encoder_prefix = "predictor.text_encoder";
    for (int64_t i = 0; i < weights.n_layer; ++i) {
        weights.predictor.duration_encoder.lstms.push_back(binding::bidirectional_lstm_with_combined_bias_from_source(
            store, source, predictor_duration_encoder_prefix + ".lstms." + std::to_string(i * 2),
            weights.hidden_dim + weights.style_dim, weights.hidden_dim / 2, matrix, projections.bias));
        weights.predictor.duration_encoder.ada_layer_norms.push_back(
            load_style_affine(store, source, predictor_duration_encoder_prefix + ".lstms." + std::to_string(i * 2 + 1),
                              weights.hidden_dim, projections));
    }
    weights.predictor.lstm = binding::bidirectional_lstm_with_combined_bias_from_source(
        store, source, "predictor.lstm", weights.hidden_dim + weights.style_dim, weights.hidden_dim / 2, matrix,
        projections.bias);
    weights.predictor.duration_proj =
        binding::linear_from_source(store, source, "predictor.duration_proj.linear_layer", matrix, projections.bias,
                                    binding::linear_config(weights.hidden_dim, weights.max_dur, true));
    weights.predictor.shared = binding::bidirectional_lstm_with_combined_bias_from_source(
        store, source, "predictor.shared", weights.hidden_dim + weights.style_dim, weights.hidden_dim / 2, matrix,
        projections.bias);
    auto load_branch = [&](const std::string & prefix, std::vector<StyleTts2Weights::AdainResBlock1dWeights> & blocks) {
        blocks.push_back(load_adain_resblock(store, source, prefix + ".0", weights.hidden_dim, weights.hidden_dim,
                                             false, projections, conv_storage_type));
        blocks.push_back(load_adain_resblock(store, source, prefix + ".1", weights.hidden_dim, weights.hidden_dim / 2,
                                             true, projections, conv_storage_type));
        blocks.push_back(load_adain_resblock(store, source, prefix + ".2", weights.hidden_dim / 2,
                                             weights.hidden_dim / 2, false, projections, conv_storage_type));
    };
    load_branch("predictor.F0", weights.predictor.f0_blocks);
    load_branch("predictor.N", weights.predictor.n_blocks);
    weights.predictor.f0_proj = load_conv1d(store, source, "predictor.F0_proj",
                                            {weights.hidden_dim / 2, 1, 1, 1, 0, 1, true}, conv_storage_type, false);
    weights.predictor.n_proj = load_conv1d(store, source, "predictor.N_proj",
                                           {weights.hidden_dim / 2, 1, 1, 1, 0, 1, true}, conv_storage_type, false);

    weights.decoder.encode =
        load_adain_resblock(store, source, "decoder.encode", 514, 1024, false, projections, conv_storage_type);
    weights.decoder.decode.push_back(
        load_adain_resblock(store, source, "decoder.decode.0", 1090, 1024, false, projections, conv_storage_type));
    weights.decoder.decode.push_back(
        load_adain_resblock(store, source, "decoder.decode.1", 1090, 1024, false, projections, conv_storage_type));
    weights.decoder.decode.push_back(
        load_adain_resblock(store, source, "decoder.decode.2", 1090, 1024, false, projections, conv_storage_type));
    weights.decoder.decode.push_back(
        load_adain_resblock(store, source, "decoder.decode.3", 1090, 512, true, projections, conv_storage_type));
    weights.decoder.f0_conv =
        load_conv1d(store, source, "decoder.F0_conv", {1, 1, 3, 2, 1, 1, true}, conv_storage_type);
    weights.decoder.n_conv = load_conv1d(store, source, "decoder.N_conv", {1, 1, 3, 2, 1, 1, true}, conv_storage_type);
    weights.decoder.asr_res =
        load_conv1d(store, source, "decoder.asr_res.0", {512, 64, 1, 1, 0, 1, true}, conv_storage_type);

    auto & generator = weights.decoder.generator;
    generator.ups.push_back(load_weight_norm_conv_transpose1d(store, source, "decoder.generator.ups.0", 512, 256, 20,
                                                              10, 5, 0, 1, true, conv_storage_type));
    generator.ups.push_back(load_weight_norm_conv_transpose1d(store, source, "decoder.generator.ups.1", 256, 128, 12, 6,
                                                              3, 0, 1, true, conv_storage_type));
    generator.noise_convs.push_back(load_conv1d(store, source, "decoder.generator.noise_convs.0",
                                                {22, 256, 12, 6, 3, 1, true}, conv_storage_type, false));
    generator.noise_convs.push_back(load_conv1d(store, source, "decoder.generator.noise_convs.1",
                                                {22, 128, 1, 1, 0, 1, true}, conv_storage_type, false));
    generator.noise_res.push_back(load_generator_resblock(store, source, "decoder.generator.noise_res.0", 256, 7,
                                                          {1, 3, 5}, projections, conv_storage_type));
    generator.noise_res.push_back(load_generator_resblock(store, source, "decoder.generator.noise_res.1", 128, 11,
                                                          {1, 3, 5}, projections, conv_storage_type));

    for (const auto & up : generator.ups) {
        for (size_t branch = 0; branch < config.resblock_kernel_sizes.size(); ++branch) {
            generator.resblocks.push_back(load_generator_resblock(
                store, source, "decoder.generator.resblocks." + std::to_string(generator.resblocks.size()),
                up.config.out_channels, config.resblock_kernel_sizes[branch], config.resblock_dilation_sizes.at(branch),
                projections, conv_storage_type));
        }
    }
    generator.conv_post =
        load_conv1d(store, source, "decoder.generator.conv_post", {128, 22, 7, 1, 3, 1, true}, conv_storage_type);
    generator.harmonic_weights =
        source.require_f32("decoder.generator.m_source.l_linear.weight", {1, generator.harmonic_num + 1});
    generator.harmonic_bias = source.require_f32("decoder.generator.m_source.l_linear.bias", {1}).front();

    weights.store->upload();
}

namespace {
core::TensorValue heads_from_linear(core::ModuleBuildContext & ctx, const core::TensorValue & value, int64_t batch,
                                    int64_t token_count, int64_t num_heads, int64_t head_dim) {
    auto logical =
        core::reshape_tensor(ctx, value, core::TensorShape::from_dims({batch, token_count, num_heads, head_dim}));
    auto heads = modules::TransposeModule({{0, 2, 1, 3}, logical.shape.rank}).build(ctx, logical);
    return core::ensure_backend_addressable_layout(ctx, heads);
}

core::TensorValue albert_attention(core::ModuleBuildContext & ctx, const core::TensorValue & x,
                                   const core::TensorValue & mask, const StyleTts2Weights::AlbertWeights & bert,
                                   const StyleTts2Weights::AlbertAttentionWeights & attention) {
    const int64_t batch = x.shape.dims[0];
    const int64_t token_count = x.shape.dims[1];
    const int64_t head_dim = bert.hidden_size / bert.num_attention_heads;

    const LinearModule projection({bert.hidden_size, bert.hidden_size, true});
    auto q = projection.build(ctx, x, attention.query);
    auto k = projection.build(ctx, x, attention.key);
    auto v = projection.build(ctx, x, attention.value);

    auto q_heads = heads_from_linear(ctx, q, batch, token_count, bert.num_attention_heads, head_dim);
    auto k_heads = heads_from_linear(ctx, k, batch, token_count, bert.num_attention_heads, head_dim);
    auto v_heads = heads_from_linear(ctx, v, batch, token_count, bert.num_attention_heads, head_dim);

    auto context =
        ScaledDotProductAttentionModule({head_dim, ScaledDotProductAttentionLowering::Explicit, GGML_PREC_DEFAULT})
            .build(ctx, q_heads, k_heads, v_heads, mask);
    context = core::ensure_backend_addressable_layout(ctx, context);
    auto attn_input =
        core::reshape_tensor(ctx, context, core::TensorShape::from_dims({batch, token_count, bert.hidden_size}));

    auto attn = projection.build(ctx, attn_input, attention.dense);
    attn = modules::AddModule{}.build(ctx, attn, x);
    return modules::LayerNormModule({bert.hidden_size, bert.norm_eps}).build(ctx, attn, attention.layer_norm);
}

core::TensorValue albert_layer(core::ModuleBuildContext & ctx, const core::TensorValue & x,
                               const core::TensorValue & mask, const StyleTts2Weights::AlbertWeights & bert,
                               const StyleTts2Weights::AlbertLayerWeights & layer, StyleTts2PlbertModule::Gelu gelu) {
    auto y = albert_attention(ctx, x, mask, bert, layer.attention);
    auto ffn = modules::LinearModule({bert.hidden_size, bert.intermediate_size, true}).build(ctx, y, layer.ffn);
    // Explicit tanh and GGML's fused GELU round differently.
    if (gelu == StyleTts2PlbertModule::Gelu::ExplicitTanh) {
        auto * input = ffn.tensor;
        constexpr float kCubeCoeff = 0.044715f;
        constexpr float kScale = 0.7978845608028654f; // sqrt(2 / pi)
        ggml_tensor * x_sq = ggml_mul(ctx.ggml, input, input);
        ggml_tensor * x_cube = ggml_mul(ctx.ggml, x_sq, input);
        ggml_tensor * inner = ggml_add(ctx.ggml, input, ggml_scale(ctx.ggml, x_cube, kCubeCoeff));
        ggml_tensor * tanh_term = ggml_tanh(ctx.ggml, ggml_scale(ctx.ggml, inner, kScale));
        ggml_tensor * shifted = ggml_scale_bias(ctx.ggml, tanh_term, 1.0f, 1.0f);
        ggml_tensor * scaled = ggml_scale(ctx.ggml, ggml_mul(ctx.ggml, input, shifted), 0.5f);
        ffn = core::wrap_tensor(scaled, ffn.shape, GGML_TYPE_F32);
    } else
        ffn = modules::GeluModule({modules::GeluApproximation::Tanh}).build(ctx, ffn);
    ffn = modules::LinearModule({bert.intermediate_size, bert.hidden_size, true}).build(ctx, ffn, layer.ffn_output);
    ffn = modules::AddModule{}.build(ctx, ffn, y);
    return modules::LayerNormModule({bert.hidden_size, bert.norm_eps}).build(ctx, ffn, layer.full_layer_layer_norm);
}

} // namespace

core::TensorValue StyleTts2PlbertModule::build(core::ModuleBuildContext & ctx, int64_t capacity,
                                               const StyleTts2Weights & weights, bool project_hidden, Gelu gelu) {
    const auto shape = core::TensorShape::from_dims({1, capacity});
    ids_ = core::make_tensor(ctx, GGML_TYPE_I32, shape);
    mask_ = core::make_tensor(ctx, GGML_TYPE_F16, core::TensorShape::from_dims({1, 1, capacity, capacity}));
    positions_ = core::make_tensor(ctx, GGML_TYPE_I32, shape);
    token_types_ = core::make_tensor(ctx, GGML_TYPE_I32, shape);
    ggml_set_input(ids_.tensor);
    ggml_set_input(mask_.tensor);
    ggml_set_input(positions_.tensor);
    ggml_set_input(token_types_.tensor);
    // Keep the fixed inputs live across graph executions.
    ggml_set_output(positions_.tensor);
    ggml_set_output(token_types_.tensor);

    const auto & bert = weights.bert;
    const auto & emb = bert.embeddings;
    auto word = EmbeddingModule({weights.n_token, emb.width}).build(ctx, ids_, emb.word_embeddings);
    auto pos = EmbeddingModule({weights.context_length, emb.width}).build(ctx, positions_, emb.position_embeddings);
    auto tok = EmbeddingModule({2, emb.width}).build(ctx, token_types_, emb.token_type_embeddings);
    auto x = AddModule{}.build(ctx, AddModule{}.build(ctx, word, pos), tok);
    x = LayerNormModule({emb.width, bert.norm_eps}).build(ctx, x, emb.layer_norm);
    x = LinearModule({emb.width, bert.hidden_size, true}).build(ctx, x, bert.embedding_hidden_mapping_in);
    for (int64_t i = 0; i < bert.num_hidden_layers; ++i)
        x = albert_layer(ctx, x, mask_, bert, bert.shared_layer, gelu);
    if (project_hidden)
        return LinearModule({bert.hidden_size, weights.hidden_dim, true}).build(ctx, x, weights.bert_encoder);
    return x;
}

void StyleTts2PlbertModule::initialize_inputs() const {
    std::vector<int32_t> positions(ids_.shape.last_dim());
    std::iota(positions.begin(), positions.end(), 0);
    core::write_tensor_i32(positions_, positions);
    core::write_tensor_i32(token_types_, std::vector<int32_t>(positions.size(), 0));
}

void StyleTts2PlbertModule::set_tokens(const std::vector<int32_t> & tokens, const char * timing_prefix) const {
    const size_t capacity = static_cast<size_t>(ids_.shape.last_dim());
    if (tokens.empty() || tokens.size() > capacity)
        throw std::runtime_error("PL-BERT input length exceeds prepared capacity");
    std::vector<int32_t> padded(capacity, 0);
    std::copy(tokens.begin(), tokens.end(), padded.begin());
    std::vector<ggml_fp16_t> mask;
    const double mask_ms = debug::measure_ms([&] {
        mask.assign(capacity * capacity, ggml_fp32_to_fp16(-65504.0f));
        for (size_t row = 0; row < tokens.size(); ++row)
            std::fill_n(mask.begin() + row * capacity, tokens.size(), ggml_fp32_to_fp16(0.0f));
    });
    const double upload_ms = debug::measure_ms([&] {
        core::write_tensor_i32(ids_, padded);
        ggml_backend_tensor_set(mask_.tensor, mask.data(), 0, ggml_nbytes(mask_.tensor));
    });
    if (timing_prefix) {
        debug::timing_log_scalar(std::string(timing_prefix) + ".mask_build_ms", mask_ms);
        debug::timing_log_scalar(std::string(timing_prefix) + ".input_upload_ms", upload_ms);
    }
}

namespace {
using debug::measure_ms;
using Normalization = StyleTts2GeneratorConfig::Normalization;
ggml_tensor * adain(ggml_context * ctx, ggml_tensor * x, const StyleTts2Weights::StyleAffine & weights,
                    const core::TensorValue & style, Normalization normalization, ggml_custom3_op_t cpu_adain) {
    const int64_t channels = x->ne[1];
    core::ModuleBuildContext build_ctx = {};
    build_ctx.ggml = ctx;
    const auto affine = LinearModule({style.shape.last_dim(), 2 * channels, true}).build(build_ctx, style, weights.fc);
    const auto scale_delta = modules::SliceModule({1, 0, channels}).build(build_ctx, affine);
    const auto shift = modules::SliceModule({1, channels, channels}).build(build_ctx, affine);
    auto scale = ScaleBiasModule({1, 1}).build(build_ctx, scale_delta);
    auto gamma = core::reshape_tensor(build_ctx, scale, core::TensorShape::from_dims({channels}));
    auto beta = core::reshape_tensor(build_ctx, shift, core::TensorShape::from_dims({channels}));
    if (cpu_adain && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x)) {
        return ggml_map_custom3(ctx, x, gamma.tensor, beta.tensor, cpu_adain, GGML_N_TASKS_MAX,
                                const_cast<float *>(&weights.eps));
    }
    const auto input =
        core::wrap_tensor(x, core::TensorShape::from_dims({x->ne[2], channels, x->ne[0]}), GGML_TYPE_F32);
    if (normalization == Normalization::GgmlNorm)
        return AdaptiveInstanceNorm1dModule({channels, weights.eps}).build(build_ctx, input, {gamma, beta}).tensor;

    // Preserve the explicit two-pass variance and division rounding for this lowering.
    const ReduceMeanModule mean({-1});
    auto avg = mean.build(build_ctx, input);
    auto centered = core::wrap_tensor(ggml_sub(ctx, x, avg.tensor), input.shape, GGML_TYPE_F32);
    auto variance = mean.build(build_ctx, MulModule().build(build_ctx, centered, centered));
    auto adjusted = ScaleBiasModule({1, weights.eps}).build(build_ctx, variance);
    auto normalized =
        core::wrap_tensor(ggml_div(ctx, centered.tensor, ggml_sqrt(ctx, adjusted.tensor)), input.shape, GGML_TYPE_F32);
    auto shape = core::TensorShape::from_dims({1, channels, 1});
    auto scaled = MulModule(true).build(build_ctx, normalized, core::reshape_tensor(build_ctx, gamma, shape));
    return AddModule(false, true).build(build_ctx, scaled, core::reshape_tensor(build_ctx, beta, shape)).tensor;
}

} // namespace

void StyleTts2PredictorModule::prepare_mask(core::ModuleBuildContext & ctx, int64_t capacity) {
    valid_mask_ = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({capacity, 1}));
    ggml_set_input(valid_mask_.tensor);
}

void StyleTts2PredictorModule::set_valid_tokens(int64_t count) const {
    if (!valid_mask_.tensor)
        return;
    std::vector<float> mask(valid_mask_.shape.dims[0], 0.0f);
    std::fill_n(mask.begin(), count, 1.0f);
    core::write_tensor_f32(valid_mask_, mask);
}

void StyleTts2PredictorModule::initialize_states() const {
    for (auto * state : states_) {
        const std::vector<float> zeros(ggml_nelements(state), 0.0f);
        ggml_backend_tensor_set(state, zeros.data(), 0, ggml_nbytes(state));
    }
}

core::TensorValue StyleTts2PredictorModule::bidirectional(core::ModuleBuildContext & ctx,
                                                          const core::TensorValue & input,
                                                          const CombinedBiasLSTMWeights & weights,
                                                          const core::TensorValue * mask) {
    auto zero = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, weights.hidden_size}));
    ggml_set_input(zero.tensor);
    ggml_set_output(zero.tensor);
    states_.push_back(zero.tensor);
    const auto forward =
        build_combined_bias_lstm(ctx, input, weights, false, zero, zero, mask, LSTMPadding::Reset, assembly_);
    const auto reverse =
        build_combined_bias_lstm(ctx, input, weights, true, zero, zero, mask, LSTMPadding::Reset, assembly_);
    return ConcatModule({1}).build(ctx, forward.sequence, reverse.sequence);
}

StyleTts2PredictorModule::Durations StyleTts2PredictorModule::duration(core::ModuleBuildContext & ctx,
                                                                       const StyleTts2Weights & weights,
                                                                       const core::TensorValue & hidden,
                                                                       const core::TensorValue & style,
                                                                       const core::TensorValue & speed) {
    const auto * mask = valid_mask_.tensor ? &valid_mask_ : nullptr;
    const auto & p = weights.predictor;
    const auto & encoder = p.duration_encoder;
    const auto repeated =
        RepeatModule({core::TensorShape::from_dims({hidden.shape.dims[0], style.shape.dims[1]})}).build(ctx, style);
    auto features = ConcatModule({1}).build(ctx, hidden, repeated);
    for (size_t i = 0; i < encoder.lstms.size(); ++i) {
        const auto sequence = bidirectional(ctx, features, encoder.lstms[i], mask);
        const auto & norm = encoder.ada_layer_norms[i];
        const auto width = sequence.shape.last_dim();
        auto affine = LinearModule({style.shape.last_dim(), 2 * width, true}).build(ctx, style, norm.fc);
        const auto scale = SliceModule({1, 0, width}).build(ctx, affine);
        const auto shift = SliceModule({1, width, width}).build(ctx, affine);
        auto normalized = AdaptiveLayerNormModule({width, norm.eps, AdaptiveLayerNormMode::LayerAffine})
                              .build(ctx, sequence, {shift, scale});
        features = ConcatModule({1}).build(ctx, normalized, repeated);
    }
    auto sequence = bidirectional(ctx, features, p.lstm, mask);
    auto logits = LinearModule({weights.hidden_dim, weights.max_dur, true}).build(ctx, sequence, p.duration_proj);
    auto summed = ReduceSumModule({-1}).build(ctx, SigmoidModule().build(ctx, logits));
    return {features, core::wrap_tensor(ggml_div(ctx.ggml, summed.tensor, speed.tensor), summed.shape, GGML_TYPE_F32)};
}

core::TensorValue StyleTts2PredictorModule::text(core::ModuleBuildContext & ctx,
                                                 const StyleTts2Weights::TextEncoderWeights & weights,
                                                 const core::TensorValue & ids) {
    const auto * mask = valid_mask_.tensor ? &valid_mask_ : nullptr;
    auto x = EmbeddingModule({weights.embedding.shape.dims[0], weights.embedding.shape.dims[1]})
                 .build(ctx, ids, weights.embedding);
    const auto tokens = x.shape.dims[0];
    core::TensorValue frame_mask;
    if (mask) {
        x = MulModule(true).build(ctx, x, *mask);
        frame_mask = core::reshape_tensor(ctx, *mask, core::TensorShape::from_dims({1, 1, tokens}));
    }
    auto ct = TransposeModule({{1, 0, 2, 3}, 2}).build(ctx, x);
    auto y = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, ct),
                                  core::TensorShape::from_dims({1, ct.shape.dims[0], tokens}));
    const TransposeModule swap({{0, 2, 1, 3}, 3});
    for (const auto & block : weights.cnn) {
        y = Conv1dModule(block.conv.config()).build(ctx, y, block.conv);
        auto norm =
            LayerNormModule({block.conv.out_channels, 1.0e-5f}).build(ctx, swap.build(ctx, y), block.layer_norm);
        y = LeakyReluModule({0.2f}).build(ctx, swap.build(ctx, norm));
        if (mask)
            y = MulModule(true).build(ctx, y, frame_mask);
    }
    auto btc = core::ensure_backend_addressable_layout(ctx, swap.build(ctx, y));
    auto tc = core::reshape_tensor(ctx, btc, core::TensorShape::from_dims({tokens, btc.shape.dims[2]}));
    return bidirectional(ctx, tc, weights.lstm, mask);
}

StyleTts2PredictorTailModule::Outputs
StyleTts2PredictorTailModule::build(core::ModuleBuildContext & ctx, const StyleTts2Weights & weights,
                                    ggml_tensor * shared, ggml_tensor * asr, const core::TensorValue & predictor_style,
                                    const core::TensorValue & decoder_style) const {
    // Keep channels and time in the same order across both branches.
    auto ct = [](ggml_tensor * x) {
        return core::wrap_tensor(x, core::TensorShape::from_dims({x->ne[1], x->ne[0]}), GGML_TYPE_F32);
    };
    auto conv = [&](const core::TensorValue & x, const StyleTts2Weights::Conv1d & layer) {
        auto input = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
                                          core::TensorShape::from_dims({1, layer.in_channels, x.shape.dims[1]}));
        auto y = Conv1dModule(layer.config()).build(ctx, input, layer);
        return core::reshape_tensor(ctx, y, core::TensorShape::from_dims({layer.out_channels, y.shape.dims[2]}));
    };
    const LeakyReluModule activation({0.2f});
    auto residual = [&](const core::TensorValue & x, const StyleTts2Weights::AdainResBlock1dWeights & block,
                        const core::TensorValue & style) {
        auto shortcut = x;
        if (block.upsample)
            shortcut = Interpolate1dModule({x.shape.dims[1] * 2, Interpolate1dMode::Nearest}).build(ctx, x);
        if (block.learned_sc)
            shortcut = conv(shortcut, block.conv1x1);
        auto y = activation.build(ctx, ct(adain(ctx.ggml, x.tensor, block.norm1, style, normalization, cpu_adain)));
        if (block.upsample) {
            const auto & pool = block.pool;
            const auto & cfg = pool.config;
            auto input =
                core::reshape_tensor(ctx, y, core::TensorShape::from_dims({1, cfg.in_channels, y.shape.dims[1]}));
            auto kernel = pool.depthwise_weight;
            if (kernel.type != GGML_TYPE_F32)
                kernel =
                    core::wrap_tensor(ggml_cast(ctx.ggml, kernel.tensor, GGML_TYPE_F32), kernel.shape, GGML_TYPE_F32);
            auto up = DepthwiseConvTranspose1dModule(
                          {cfg.in_channels, cfg.kernel_size, static_cast<int>(cfg.stride), cfg.use_bias})
                          .build(ctx, input, {kernel, pool.weights.bias});
            const auto frames = shortcut.shape.dims[1];
            auto crop = SliceModule({2, pool.padding, frames}).build(ctx, up);
            y = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, crop),
                                     core::TensorShape::from_dims({cfg.out_channels, frames}));
        }
        y = conv(y, block.conv1);
        y = activation.build(ctx, ct(adain(ctx.ggml, y.tensor, block.norm2, style, normalization, cpu_adain)));
        auto sum = AddModule{}.build(ctx, conv(y, block.conv2), shortcut);
        return ct(ggml_scale(ctx.ggml, sum.tensor, 0.7071067811865475f));
    };
    Outputs out{};
    const auto & p = weights.predictor;
    const auto & d = weights.decoder;
    core::TensorValue pitch, noise;
    out.prosody_ms = measure_ms([&] {
        auto f0 = ct(shared), n = f0;
        for (const auto & block : p.f0_blocks)
            f0 = residual(f0, block, predictor_style);
        for (const auto & block : p.n_blocks)
            n = residual(n, block, predictor_style);
        f0 = conv(f0, p.f0_proj);
        out.f0 = f0.tensor;
        n = conv(n, p.n_proj);
        pitch = conv(f0, d.f0_conv);
        noise = conv(n, d.n_conv);
    });
    out.decoder_ms = measure_ms([&] {
        const ConcatModule concat({0});
        const auto features = ct(asr);
        auto x = concat.build(ctx, concat.build(ctx, features, pitch), noise);
        x = residual(x, d.encode, decoder_style);
        auto cond = concat.build(ctx, conv(features, d.asr_res), concat.build(ctx, pitch, noise));
        bool condition = true;
        for (const auto & block : d.decode) {
            if (condition)
                x = concat.build(ctx, x, cond);
            x = residual(x, block, decoder_style);
            if (block.upsample)
                condition = false;
        }
        out.decoder = x.tensor;
    });
    return out;
}

namespace {
struct GeneratorBuilder {
    ggml_context * ctx;
    const StyleTts2GeneratorConfig & config;
    bool cpu;
    bool phase_shuffle;
    ggml_tensor * snake(ggml_tensor * x, const core::TensorValue & alpha) {
        if (cpu && x->type == GGML_TYPE_F32 && alpha.type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
            ggml_is_contiguous(alpha.tensor)) {
            return ggml_map_custom2(ctx, x, alpha.tensor, config.snake, GGML_N_TASKS_MAX, nullptr);
        }
        core::ModuleBuildContext build_ctx = {};
        build_ctx.ggml = ctx;
        const int64_t batch = x->ne[2];
        const int64_t channels = x->ne[1];
        const int64_t frames = x->ne[0];
        const auto input = core::wrap_tensor(x, core::TensorShape::from_dims({batch, channels, frames}), GGML_TYPE_F32);
        modules::Snake1dWeights weights = {};
        weights.alpha = core::wrap_tensor(ggml_reshape_1d(ctx, alpha.tensor, channels),
                                          core::TensorShape::from_dims({channels}), alpha.type);
        const auto output = modules::Snake1dModule({channels}).build(build_ctx, input, weights);
        return output.tensor;
    }

    ggml_tensor * conv1d(ggml_tensor * input, const StyleTts2Weights::Conv1d & conv) {
        if (conv.groups != 1) {
            throw std::runtime_error("StyleTTS2 generator conv1d requires groups == 1");
        }
        core::ModuleBuildContext build_ctx = {};
        build_ctx.ggml = ctx;
        if (cpu && conv.kernel == 1 && conv.stride == 1 && conv.padding == 0 && conv.dilation == 1 &&
            input->ne[2] == 1) {
            const auto x = core::wrap_tensor(input, core::TensorShape::from_dims({1, conv.in_channels, input->ne[0]}),
                                             GGML_TYPE_F32);
            auto projected = PointwiseConv1dModule({conv.in_channels, conv.out_channels, conv.use_bias, PointwiseConv1dImpl::Linear})
                                 .build(build_ctx, x, conv);
            return core::ensure_backend_addressable_layout(build_ctx, projected).tensor;
        }
        if (cpu && input->ne[2] == 1 && input->type == GGML_TYPE_F32 && conv.weight.tensor->type == GGML_TYPE_F32) {
            const int64_t frames =
                (input->ne[0] + 2 * conv.padding - conv.dilation * (conv.kernel - 1) - 1) / conv.stride + 1;
            // im2col understands channel strides; only the time axis must be packed.
            ggml_tensor * args[] = {input->nb[0] == sizeof(float) ? input : ggml_cont(ctx, input)};
            ggml_tensor * columns =
                ggml_custom_4d(ctx, GGML_TYPE_F32, conv.in_channels * conv.kernel, frames, 1, 1, args, 1, config.im2col,
                               GGML_N_TASKS_MAX, const_cast<StyleTts2Weights::Conv1d *>(&conv));
            ggml_tensor * weights =
                ggml_reshape_2d(ctx, conv.weight.tensor, conv.in_channels * conv.kernel, conv.out_channels);
            ggml_tensor * y = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, columns, weights), frames, conv.out_channels, 1);
            if (conv.use_bias) {
                y = ggml_add(ctx, y, ggml_reshape_3d(ctx, conv.bias->tensor, 1, conv.out_channels, 1));
            }
            return y;
        }
        const auto input_bct = core::wrap_tensor(
            input, core::TensorShape::from_dims({input->ne[2], input->ne[1], input->ne[0]}), GGML_TYPE_F32);
        return modules::Conv1dModule(conv.config()).build(build_ctx, input_bct, conv).tensor;
    }

    ggml_tensor * upsample(ggml_tensor * input, const StyleTts2Weights::Upsample & conv) {
        if (conv.groups != 1) {
            throw std::runtime_error("StyleTTS2 generator conv_transpose1d requires groups == 1");
        }
        core::ModuleBuildContext build_ctx = {};
        build_ctx.ggml = ctx;
        const auto input_bct =
            core::wrap_tensor(ggml_cont(ctx, input),
                              core::TensorShape::from_dims({input->ne[2], input->ne[1], input->ne[0]}), GGML_TYPE_F32);
        auto output_bct = modules::ConvTranspose1dModule(conv.config).build(build_ctx, input_bct, conv.weights);
        const int64_t cropped_len =
            (input->ne[0] - 1) * conv.config.stride - 2 * conv.padding + conv.config.kernel_size + conv.output_padding;
        const auto cropped = SliceModule({2, conv.padding, cropped_len}).build(build_ctx, output_bct);
        return core::ensure_backend_addressable_layout(build_ctx, cropped).tensor;
    }

    ggml_tensor * shuffle(ggml_tensor * input, const StyleTts2Weights::Upsample & conv) {
        ggml_tensor * phases = conv1d(input, *conv.phase_shuffle_conv);
        phases = ggml_reshape_4d(ctx, phases, phases->ne[0], conv.config.stride, conv.config.out_channels, 1);
        ggml_tensor * interleaved = ggml_cont(ctx, ggml_permute(ctx, phases, 1, 0, 2, 3));
        return ggml_reshape_3d(ctx, interleaved, input->ne[0] * conv.config.stride, conv.config.out_channels, 1);
    }
    ggml_tensor * resblock(ggml_tensor * x, const StyleTts2Weights::GeneratorResBlockWeights & block,
                           const core::TensorValue & style) {
        ggml_tensor * current = x;
        for (size_t i = 0; i < block.convs1.size(); ++i) {
            ggml_tensor * xt =
                adain(ctx, current, block.adain1[i], style, config.normalization, cpu ? config.adain : nullptr);
            xt = snake(xt, block.alpha1[i]);
            xt = conv1d(xt, block.convs1[i]);
            xt = adain(ctx, xt, block.adain2[i], style, config.normalization, cpu ? config.adain : nullptr);
            xt = snake(xt, block.alpha2[i]);
            xt = conv1d(xt, block.convs2[i]);
            current = ggml_add(ctx, xt, current);
        }
        return current;
    }

    ggml_tensor * build(const StyleTts2Weights::GeneratorWeights & weights, ggml_tensor * current,
                        ggml_tensor * conditioning, const core::TensorValue & style) {
        core::ModuleBuildContext build_ctx{ctx};
        auto bct = [](ggml_tensor * x) {
            return core::wrap_tensor(x, core::TensorShape::from_dims({x->ne[2], x->ne[1], x->ne[0]}), GGML_TYPE_F32);
        };
        const auto branches = weights.resblocks.size() / weights.ups.size();
        for (size_t i = 0; i < weights.ups.size(); ++i) {
            auto * source = conv1d(conditioning, weights.noise_convs[i]);
            source = resblock(source, weights.noise_res[i], style);
            const auto & up = weights.ups[i];
            auto * x = LeakyReluModule({0.1f}).build(build_ctx, bct(current)).tensor;
            x = phase_shuffle && up.phase_shuffle_conv ? shuffle(x, up) : upsample(x, up);
            if (i + 1 == weights.ups.size()) {
                x = ReflectPad1dModule({1, 0}).build(build_ctx, bct(x)).tensor;
            }
            x = ggml_add(ctx, x, source);
            ggml_tensor * sum = nullptr;
            for (size_t j = 0; j < branches; ++j) {
                auto * branch = resblock(x, weights.resblocks[i * branches + j], style);
                sum = sum ? ggml_add(ctx, sum, branch) : branch;
            }
            current = ggml_scale(ctx, sum, 1.0f / static_cast<float>(branches));
        }
        return ggml_cont(ctx,
                         conv1d(LeakyReluModule({0.01f}).build(build_ctx, bct(current)).tensor, weights.conv_post));
    }
};

constexpr float kPi = 3.14159265358979323846f;

struct DeterministicRng {
    uint64_t state = 0;
    bool has_spare = false;
    float spare = 0.0f;

    explicit DeterministicRng(uint64_t seed) : state(seed) {}

    uint32_t next_u32() {
        state = state * 6364136223846793005ULL + 1ULL;
        return static_cast<uint32_t>(state >> 32);
    }

    float uniform01() { return (static_cast<float>(next_u32()) + 0.5f) / 4294967296.0f; }

    float normal() {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        const float u1 = std::max(uniform01(), 1.0e-12f);
        const float u2 = uniform01();
        const float radius = std::sqrt(-2.0f * std::log(u1));
        const float theta = 2.0f * kPi * u2;
        spare = radius * std::sin(theta);
        has_spare = true;
        return radius * std::cos(theta);
    }
};

struct HarmonicSource {
    core::PreparedGraph graph;
    ggml_tensor *phase_in, *noise_in, *voiced_in, *output;
    HarmonicSource(const core::ExecutionContext & execution, const StyleTts2Weights::GeneratorWeights & generator,
                   int64_t sample_count, int64_t harmonic_dims, const std::string & label)
        : graph(execution, {label, ggml_graph_overhead_custom(4096, false) + 4096 * ggml_tensor_overhead(), 4096}) {
        auto * ctx = graph.build_context().ggml;
        phase_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, sample_count, harmonic_dims);
        noise_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, sample_count, harmonic_dims);
        voiced_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, sample_count);
        ggml_set_input(phase_in);
        ggml_set_input(noise_in);
        ggml_set_input(voiced_in);

        ggml_tensor * unvoiced = ggml_scale_bias(ctx, voiced_in, -1.0f, 1.0f);
        ggml_tensor * noise_amp = ggml_add(ctx, ggml_scale(ctx, voiced_in, generator.noise_std),
                                           ggml_scale(ctx, unvoiced, generator.sine_amp / 3.0f));
        ggml_tensor * merged =
            ggml_scale_bias(ctx, ggml_view_1d(ctx, phase_in, sample_count, 0), 0.0f, generator.harmonic_bias);
        for (int64_t h = 0; h < harmonic_dims; ++h) {
            const size_t row_offset = static_cast<size_t>(h * sample_count) * sizeof(float);
            ggml_tensor * phase_h = ggml_view_1d(ctx, phase_in, sample_count, row_offset);
            ggml_tensor * noise_h = ggml_view_1d(ctx, noise_in, sample_count, row_offset);
            ggml_tensor * base_sine = ggml_scale(ctx, ggml_sin(ctx, phase_h), generator.sine_amp);
            ggml_tensor * voiced_sine = ggml_mul(ctx, base_sine, voiced_in);
            ggml_tensor * noisy_sine = ggml_add(ctx, voiced_sine, ggml_mul(ctx, noise_amp, noise_h));
            merged =
                ggml_add(ctx, merged, ggml_scale(ctx, noisy_sine, generator.harmonic_weights[static_cast<size_t>(h)]));
        }
        output = ggml_tanh(ctx, merged);
        output = ggml_cont(ctx, output);

        ggml_set_output(output);
        ggml_build_forward_expand(graph.graph(), output);
        graph.allocate();
    }
    void run(const std::vector<float> & phase, const std::vector<float> & noise, const std::vector<float> & voiced,
             std::vector<float> & out) {
        const auto prefix = graph.label() + ".graph.";
        debug::timing_log_scalar(prefix + "upload_ms", measure_ms([&] {
                                     ggml_backend_tensor_set(phase_in, phase.data(), 0, ggml_nbytes(phase_in));
                                     ggml_backend_tensor_set(noise_in, noise.data(), 0, ggml_nbytes(noise_in));
                                     ggml_backend_tensor_set(voiced_in, voiced.data(), 0, ggml_nbytes(voiced_in));
                                 }));
        debug::timing_log_scalar(prefix + "compute_ms", measure_ms([&] { graph.compute(); }));
        debug::timing_log_scalar(prefix + "read_ms", measure_ms([&] {
                                     ggml_backend_tensor_get(output, out.data(), 0, ggml_nbytes(output));
                                 }));
    }
};
} // namespace

struct StyleTts2GeneratorRuntime::Conditioner {
    const StyleTts2Weights::GeneratorWeights & generator;
    const core::ExecutionContext & execution;
    const StyleTts2GeneratorConfig & config;
    const int64_t harmonic_dims;
    const int n_threads;
    const audio::STFTConfig stft_config;
    static constexpr int64_t upsample_scale = 300;
    std::vector<float> source_signal;
    std::vector<float> valid_phase_coarse;
    std::vector<float> valid_phase_upsampled;
    std::vector<float> voiced_mask;
    std::vector<float> harmonic_noise;

    StyleTts2Conditioning conditioning;
    std::unique_ptr<HarmonicSource> source_graph;
    Conditioner(const StyleTts2Weights::GeneratorWeights & weights, const core::ExecutionContext & context,
                const StyleTts2GeneratorConfig & options)
        : generator(weights), execution(context), config(options), harmonic_dims(weights.harmonic_num + 1),
          n_threads(std::max(1, context.config().threads)),
          stft_config{weights.gen_istft_n_fft,     weights.gen_istft_hop_size, weights.gen_istft_n_fft, true,
                      audio::STFTPadMode::Reflect, audio::STFTFamily::Kokoro} {
        if (generator.harmonic_weights.size() != size_t(harmonic_dims))
            throw std::runtime_error("StyleTTS2 harmonic source affine shape mismatch");
    }
    void synthesize_source_signal(const std::vector<float> & f0_curve, int64_t valid_decoder_frames,
                                  DeterministicRng & rng) {
        const int64_t valid_sample_count = valid_decoder_frames * upsample_scale;
        std::vector<float> initial_phase(static_cast<size_t>(harmonic_dims), 0.0f);
        for (int64_t h = 1; h < harmonic_dims; ++h) {
            // Consume the same draws for zero phase so the excitation noise is seed-compatible.
            const float draw = rng.uniform01();
            if (config.initial_phase == StyleTts2GeneratorConfig::InitialPhase::RandomOvertones)
                initial_phase[static_cast<size_t>(h)] = draw;
        }
        valid_phase_coarse.resize(static_cast<size_t>(harmonic_dims * valid_decoder_frames));
#ifdef _OPENMP
#pragma omp parallel for if (harmonic_dims >= 4)
#endif
        for (int64_t h = 0; h < harmonic_dims; ++h) {
            const float harmonic = static_cast<float>(h + 1);
            float accumulated_phase = initial_phase[static_cast<size_t>(h)];
            for (int64_t t = 0; t < valid_decoder_frames; ++t) {
                accumulated_phase += std::fmod(
                    (f0_curve[static_cast<size_t>(t)] * harmonic) / static_cast<float>(generator.sampling_rate), 1.0f);
                const float phase = accumulated_phase * 2.0f * kPi;
                valid_phase_coarse[static_cast<size_t>(h * valid_decoder_frames + t)] =
                    phase * static_cast<float>(upsample_scale);
            }
        }
        harmonic_noise.resize(static_cast<size_t>(harmonic_dims * valid_sample_count));
        for (float & value : harmonic_noise) {
            value = rng.normal();
        }
        valid_phase_upsampled.resize(static_cast<size_t>(harmonic_dims * valid_sample_count));
        voiced_mask.resize(static_cast<size_t>(valid_sample_count));
#ifdef _OPENMP
#pragma omp parallel for if (valid_sample_count >= 4096)
#endif
        for (int64_t t = 0; t < valid_sample_count; ++t) {
            const int64_t frame = std::min<int64_t>(t / upsample_scale, valid_decoder_frames - 1);
            const float uv_t = f0_curve[static_cast<size_t>(frame)] > generator.voiced_threshold ? 1.0f : 0.0f;
            voiced_mask[static_cast<size_t>(t)] = uv_t;
            const float src = (static_cast<float>(t) + 0.5f) / static_cast<float>(upsample_scale) - 0.5f;
            int64_t left = 0;
            int64_t right = 0;
            float frac = 0.0f;
            if (src >= static_cast<float>(valid_decoder_frames - 1)) {
                left = valid_decoder_frames - 1;
                right = valid_decoder_frames - 1;
            } else if (src > 0.0f) {
                left = static_cast<int64_t>(std::floor(src));
                right = left + 1;
                frac = src - static_cast<float>(left);
            }
            for (int64_t h = 0; h < harmonic_dims; ++h) {
                valid_phase_upsampled[static_cast<size_t>(h * valid_sample_count + t)] =
                    valid_phase_coarse[static_cast<size_t>(h * valid_decoder_frames + left)] * (1.0f - frac) +
                    valid_phase_coarse[static_cast<size_t>(h * valid_decoder_frames + right)] * frac;
            }
        }

        source_signal.resize(valid_sample_count);
        if (!execution.uses_host_graph_plan()) {
            if (!source_graph || source_graph->output->ne[0] != valid_sample_count) {
                source_graph.reset();
                source_graph = std::make_unique<HarmonicSource>(execution, generator, valid_sample_count, harmonic_dims,
                                                                config.log_prefix + ".decoder.conditioning_source");
            }
            source_graph->run(valid_phase_upsampled, harmonic_noise, voiced_mask, source_signal);
            return;
        }
#ifdef _OPENMP
#pragma omp parallel for if (valid_sample_count >= 4096)
#endif
        for (int64_t t = 0; t < valid_sample_count; ++t) {
            float merged = generator.harmonic_bias;
            const float uv_t = voiced_mask[static_cast<size_t>(t)];
            const float noise_amp = uv_t * generator.noise_std + (1.0f - uv_t) * generator.sine_amp / 3.0f;
            for (int64_t h = 0; h < harmonic_dims; ++h) {
                const float base_sine =
                    std::sin(valid_phase_upsampled[static_cast<size_t>(h * valid_sample_count + t)]) *
                    generator.sine_amp;
                const float noisy_sine =
                    base_sine * uv_t + noise_amp * harmonic_noise[static_cast<size_t>(h * valid_sample_count + t)];
                merged += generator.harmonic_weights[static_cast<size_t>(h)] * noisy_sine;
            }
            source_signal[static_cast<size_t>(t)] = std::tanh(merged);
        }
    }

    void compute_conditioning_features(int64_t valid_decoder_frames) {
        const int64_t valid_sample_count = valid_decoder_frames * upsample_scale;
        const auto & window = audio::get_cached_stft_window(stft_config);

        const audio::AudioTensor complex = audio::STFT().compute_complex(source_signal, window, 1, valid_sample_count,
                                                                         stft_config, static_cast<size_t>(n_threads));
        const int64_t bins = complex.shape[1], frames = complex.shape[2];
        conditioning.feature_rows = 2 * bins;
        conditioning.feature_cols = frames;
        conditioning.features.resize(2 * bins * frames);
#ifdef _OPENMP
#pragma omp parallel for collapse(2) if (bins * frames >= 4096)
#endif
        for (int64_t bin = 0; bin < bins; ++bin) {
            for (int64_t frame = 0; frame < frames; ++frame) {
                const size_t base = static_cast<size_t>(((bin * frames) + frame) * 2);
                const float re = complex.values[base];
                const float im = complex.values[base + 1];
                conditioning.features[static_cast<size_t>(bin * conditioning.feature_cols + frame)] =
                    std::sqrt(re * re + im * im);
                conditioning.features[static_cast<size_t>((bin + bins) * conditioning.feature_cols + frame)] =
                    std::atan2(im, re);
            }
        }
    }
};
const StyleTts2Conditioning & StyleTts2GeneratorRuntime::condition(const std::vector<float> & f0, uint64_t seed) {
    if (f0.empty())
        throw std::runtime_error("StyleTTS2 requires nonempty F0");
    if (!conditioner_)
        conditioner_ = std::make_unique<Conditioner>(weights_, execution_, config_);
    DeterministicRng rng(seed);
    const auto prefix = config_.log_prefix + ".decoder.conditioning_";
    debug::timing_log_scalar(prefix + "source_ms",
                             measure_ms([&] { conditioner_->synthesize_source_signal(f0, f0.size(), rng); }));
    debug::timing_log_scalar(prefix + "stft_ms",
                             measure_ms([&] { conditioner_->compute_conditioning_features(f0.size()); }));
    return conditioner_->conditioning;
}

struct StyleTts2GeneratorRuntime::Graph {
    std::unique_ptr<ggml_backend, decltype(&core::free_backend)> blas{nullptr, core::free_backend};
    core::PreparedGraph prepared;
    // BLAS must precede the session CPU backend for matmul placement. PreparedGraph's
    // built-in scheduler requires the session backend first, so keep this split local.
    std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> scheduler{nullptr, ggml_backend_sched_free};
    core::TensorValue decoder, conditioning, style;
    ggml_tensor * output = nullptr;
    Graph(const core::ExecutionContext & execution, const std::string & label)
        : prepared(execution, {label, 64ull * 1024 * 1024, 65536}) {}
};

StyleTts2GeneratorRuntime::StyleTts2GeneratorRuntime(const core::ExecutionContext & execution,
                                                     const StyleTts2Weights & weights, StyleTts2GeneratorConfig config)
    : execution_(execution), weights_(weights.decoder.generator), style_dim_(weights.style_dim),
      config_(std::move(config)) {
    const auto stages = weights_.ups.size();
    if (!stages || weights_.noise_convs.size() != stages || weights_.noise_res.size() != stages ||
        weights_.resblocks.empty() || weights_.resblocks.size() % stages)
        throw std::runtime_error("StyleTTS2 generator weight layout is inconsistent");
}
StyleTts2GeneratorRuntime::~StyleTts2GeneratorRuntime() = default;
void StyleTts2GeneratorRuntime::release() {
    graph_.reset();
    conditioner_.reset();
}

void StyleTts2GeneratorRuntime::prepare(int64_t frames) {
    if (frames <= 0)
        throw std::runtime_error("StyleTTS2 generator requires positive frame counts");
    if (graph_ && graph_->decoder.tensor->ne[0] == frames)
        return;
    const auto fft = weights_.gen_istft_n_fft;
    const auto conditioning_frames =
        1 + (frames * Conditioner::upsample_scale + 2 * (fft / 2) - fft) / weights_.gen_istft_hop_size;
    const auto prefix = config_.log_prefix + ".graph.build.decoder_generator_";
    const auto label = config_.log_prefix + ".decoder.generator";
    auto next = std::move(graph_);
    const auto release_ms = measure_ms([&] {
        // Reset the graph metadata but retain the allocator across length changes.
        // BLAS owns its buffers through the scheduler and must be rebuilt separately.
        if (next && config_.reuse_workspace && !next->scheduler) {
            next->prepared.reset();
        } else {
            next.reset();
            conditioner_.reset();
        }
    });
    const auto construct_ms = measure_ms([&] {
        if (!next)
            next = std::make_unique<Graph>(execution_, label);
        auto & g = *next;
        auto * backend = execution_.backend();
        const bool cpu = execution_.uses_host_graph_plan();
        const int threads = std::max(1, execution_.config().threads);
        if (cpu && weights_.conv_post.weight.type == GGML_TYPE_F32 && ggml_backend_reg_by_name("BLAS")) {
            g.blas.reset(ggml_backend_init_by_name("BLAS", nullptr));
            if (!g.blas)
                throw std::runtime_error(label + " BLAS initialization failed");
            core::install_backend_cancellation_abort_hook(g.blas.get());
            auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(g.blas.get()));
            auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
            if (!set_threads)
                throw std::runtime_error(label + " BLAS thread control unavailable");
            set_threads(g.blas.get(), threads);
        }
        debug::trace_log_scalar(label + ".blas_enabled", bool(g.blas));
        auto * graph = g.prepared.graph();
        const auto define_ms = measure_ms([&] {
            auto * ctx = g.prepared.build_context().ggml;
            g.decoder = core::wrap_tensor(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, frames, 512, 1),
                                          core::TensorShape::from_dims({1, 512, frames}), GGML_TYPE_F32);
            g.conditioning =
                core::wrap_tensor(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, conditioning_frames, 22, 1),
                                  core::TensorShape::from_dims({1, 22, conditioning_frames}), GGML_TYPE_F32);
            g.style = core::wrap_tensor(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, style_dim_, 1),
                                        core::TensorShape::from_dims({1, style_dim_}), GGML_TYPE_F32);
            ggml_set_input(g.decoder.tensor);
            ggml_set_input(g.conditioning.tensor);
            ggml_set_input(g.style.tensor);
            GeneratorBuilder builder{ctx, config_, cpu, !cpu || g.blas || config_.phase_shuffle_on_cpu};
            g.output = builder.build(weights_, g.decoder.tensor, g.conditioning.tensor, g.style);
            ggml_set_output(g.output);
            ggml_build_forward_expand(graph, g.output);
        });
        core::set_backend_threads(backend, threads);
        const auto alloc_ms = measure_ms([&] {
            if (!g.blas) {
                g.prepared.allocate();
                return;
            }
            ggml_backend_t backends[] = {g.blas.get(), backend};
            g.scheduler.reset(ggml_backend_sched_new(backends, nullptr, 2, ggml_graph_size(graph), false, false));
            if (!g.scheduler || !ggml_backend_sched_alloc_graph(g.scheduler.get(), graph))
                throw std::runtime_error(label + " scheduled allocation failed");
            int nodes = 0;
            for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                auto * node = ggml_graph_node(graph, i);
                nodes += node->op == GGML_OP_MUL_MAT &&
                         ggml_backend_sched_get_tensor_backend(g.scheduler.get(), node) == g.blas.get();
            }
            debug::trace_log_scalar(label + ".blas_matmul_nodes", nodes);
        });
        debug::timing_log_scalar(prefix + "define_ms", define_ms);
        debug::timing_log_scalar(prefix + "alloc_ms", alloc_ms);
        graph_ = std::move(next);
    });
    debug::timing_log_scalar(prefix + "release_ms", release_ms);
    debug::timing_log_scalar(prefix + "construct_ms", construct_ms);
    debug::timing_log_scalar(config_.log_prefix + ".prepare.decoder_runtime_build_ms", release_ms + construct_ms);
}

std::vector<float> StyleTts2GeneratorRuntime::generate_spectrum(const StyleTts2PredictorOutput & predictor,
                                                                const StyleTts2Conditioning & conditioning,
                                                                const std::vector<float> & style) {
    if (!graph_)
        throw std::logic_error("StyleTTS2 generator is not prepared");
    auto & g = *graph_;
    const auto label = config_.log_prefix + ".decoder.generator.";
    if (conditioning.feature_rows != 22 || conditioning.feature_cols != g.conditioning.tensor->ne[0])
        throw std::runtime_error("StyleTTS2 generator conditioning shape mismatch");
    if (predictor.decoder_x_cols != g.decoder.tensor->ne[0] || predictor.decoder_x_rows != g.decoder.tensor->ne[1])
        throw std::runtime_error("StyleTTS2 generator input shape mismatch");
    const double upload = measure_ms([&] {
        if (auto * tensor = predictor.decoder_x_tensor) {
            if (!ggml_are_same_shape(tensor, g.decoder.tensor) || tensor->type != GGML_TYPE_F32)
                throw std::runtime_error("StyleTTS2 generator device input shape mismatch");
            ggml_backend_tensor_copy(tensor, g.decoder.tensor);
        } else {
            core::write_tensor_f32(g.decoder, predictor.decoder_x);
        }
    });
    debug::timing_log_scalar(label + "decoder_upload_ms", upload);
    debug::timing_log_scalar(label + "conditioning_upload_ms",
                             measure_ms([&] { core::write_tensor_f32(g.conditioning, conditioning.features); }));
    debug::timing_log_scalar(label + "style_upload_ms", measure_ms([&] { core::write_tensor_f32(g.style, style); }));
    core::set_backend_threads(execution_.backend(), std::max(1, execution_.config().threads));
    debug::timing_log_scalar(label + "graph.compute_ms", measure_ms([&] {
                                 if (!g.scheduler) {
                                     g.prepared.compute();
                                     return;
                                 }
                                 auto status = core::compute_backend_sched_graph(g.scheduler.get(), g.prepared.graph());
                                 if (status != GGML_STATUS_SUCCESS)
                                     throw std::runtime_error(label + ggml_status_to_string(status));
                             }));
    std::vector<float> out;
    debug::timing_log_scalar(label + "output_read_ms", measure_ms([&] { out = core::read_tensor_f32(g.output); }));
    return out;
}

std::vector<float> StyleTts2GeneratorRuntime::synthesize(const std::vector<float> & generator_output,
                                                         int64_t generated_frames, int64_t frames) const {
    using Synthesis = StyleTts2GeneratorConfig::Synthesis;
    const audio::STFTConfig stft{weights_.gen_istft_n_fft,    weights_.gen_istft_hop_size,
                                 weights_.gen_istft_n_fft,    true,
                                 audio::STFTPadMode::Reflect, audio::STFTFamily::Kokoro};
    const int64_t bins = stft.n_fft / 2 + 1;
    if (frames <= 0 || frames > generated_frames || generator_output.size() != size_t(2 * bins * generated_frames)) {
        throw std::runtime_error("StyleTTS2 valid spectrogram frame count "
                                 "exceeds generated output");
    }
    std::vector<float> waveform;

    std::vector<float> complex_spec(static_cast<size_t>(bins * frames * 2), 0.0f);
    for (int64_t f = 0; f < bins; ++f) {
        for (int64_t c = 0; c < frames; ++c) {
            const float value = generator_output[static_cast<size_t>(f * generated_frames + c)];
            const float mag = config_.synthesis == Synthesis::Softplus
                                  ? std::max(value, 0.0f) + std::log1p(std::exp(-std::abs(value)))
                                  : std::exp(value);
            const float phase = std::sin(generator_output[static_cast<size_t>((f + bins) * generated_frames + c)]);
            const size_t base = static_cast<size_t>((f * frames + c) * 2);
            complex_spec[base] = mag * std::cos(phase);
            complex_spec[base + 1] = mag * std::sin(phase);
        }
    }
    const auto & window = audio::get_cached_stft_window(stft);
    const int64_t samples = stft.hop_length * (frames - 1);
    waveform = audio::ISTFT().compute(complex_spec, window, 1, bins, frames, samples, stft).values;
    if (waveform.size() != size_t(samples))
        throw std::runtime_error("StyleTTS2 inverse STFT length mismatch");
    // Undo normalized synthesis when the checkpoint expects raw overlap-add.
    if (config_.synthesis == Synthesis::ExpWithoutOverlapNormalization) {
        const int64_t n_fft = stft.n_fft;
        const int64_t hop = stft.hop_length;
        const int64_t center_pad = n_fft / 2;
        std::vector<float> overlap_scale(static_cast<size_t>(samples + 2 * center_pad), 0.0f);
        for (int64_t frame = 0; frame < frames; ++frame) {
            const int64_t start = frame * hop;
            for (int64_t i = 0; i < n_fft; ++i) {
                const float value = window[static_cast<size_t>(i)];
                overlap_scale[static_cast<size_t>(start + i)] += value * value;
            }
        }
        for (int64_t i = 0; i < samples; ++i) {
            waveform[static_cast<size_t>(i)] *= overlap_scale[static_cast<size_t>(i + center_pad)];
        }
    }
    return waveform;
}

void StyleTts2PredictorOutput::validate() const {
    if (decoder_x_on_backend && !decoder_x_tensor)
        throw std::runtime_error("StyleTTS2 predictor reported backend features without a tensor");
    if (decoder_x_cols <= 0 || decoder_x_cols != static_cast<int64_t>(f0_curve.size()))
        throw std::runtime_error("StyleTTS2 predictor decoder and F0 frame counts must match and be positive");
}

std::vector<float> StyleTts2GeneratorRuntime::decode(const StyleTts2PredictorOutput & predictor,
                                                     const std::vector<float> & ref_s, uint64_t seed) {
    if (static_cast<int64_t>(ref_s.size()) != 256) {
        throw std::runtime_error("StyleTTS2 decoder requires ref_s with 256 elements");
    }

    predictor.validate();
    prepare(predictor.decoder_x_cols);
    const std::vector<float> style_decoder(ref_s.begin(), ref_s.begin() + 128);
    const StyleTts2Conditioning * conditioning = nullptr;
    const double conditioning_ms = measure_ms([&]() { conditioning = &condition(predictor.f0_curve, seed); });

    std::vector<float> generator_output;
    const double generator_ms =
        measure_ms([&]() { generator_output = generate_spectrum(predictor, *conditioning, style_decoder); });
    const int64_t bins = weights_.gen_istft_n_fft / 2 + 1;
    const int64_t generated_frames = static_cast<int64_t>(generator_output.size()) / (bins * 2);
    std::vector<float> waveform;
    const double istft_ms =
        measure_ms([&]() { waveform = synthesize(generator_output, generated_frames, conditioning->feature_cols); });
    engine::debug::timing_log_scalar(config_.log_prefix + ".decoder.conditioning_ms", conditioning_ms);
    engine::debug::timing_log_scalar(config_.log_prefix + ".decoder.generator_ms", generator_ms);
    engine::debug::timing_log_scalar(config_.log_prefix + ".decoder.istft_ms", istft_ms);

    return waveform;
}

} // namespace engine::modules
