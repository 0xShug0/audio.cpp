#include "engine/models/sortformer_diar/graph.h"

#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/attention_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>

namespace engine::models::sortformer_diar {

namespace {

constexpr size_t kInferenceGraphNodes = 16384;

int64_t conv_output_dim(int64_t input, int64_t kernel, int64_t stride, int64_t padding) {
    return (input + 2 * padding - kernel) / stride + 1;
}

modules::RelativeConformerBlockWeights make_relative_block_weights(
    const SortformerConformerLayerWeights & layer) {
    modules::ConformerConvModuleWeights conv;
    conv.norm = layer.norm_conv;
    conv.pointwise_in = layer.conv_pointwise_conv1;
    conv.depthwise = layer.conv_depthwise_conv;
    conv.depthwise_norm.scale = layer.conv_norm.scale;
    conv.depthwise_norm.bias = layer.conv_norm.bias;
    conv.pointwise_out = layer.conv_pointwise_conv2;

    modules::RelativeConformerBlockWeights out;
    out.ffn1_norm = layer.norm_feed_forward1;
    out.ffn1_fc1 = layer.ff1_linear1;
    out.ffn1_fc2 = layer.ff1_linear2;
    out.norm1 = layer.norm_self_att;
    out.self_attention = layer.self_attn;
    out.conv = conv;
    out.norm2 = layer.norm_feed_forward2;
    out.ffn2_fc1 = layer.ff2_linear1;
    out.ffn2_fc2 = layer.ff2_linear2;
    out.final_norm = layer.norm_out;
    return out;
}

SortformerTransformerBlockWeights make_transformer_block_weights(
    const SortformerTransformerLayerWeights & layer) {
    SortformerTransformerBlockWeights out;
    out.self_attention_norm = layer.self_attn_layer_norm;
    out.self_attention.query = layer.self_attn_q_proj;
    out.self_attention.key = layer.self_attn_k_proj;
    out.self_attention.value = layer.self_attn_v_proj;
    out.self_attention.output = layer.self_attn_out_proj;
    out.feed_forward_norm = layer.final_layer_norm;
    out.feed_forward_fc1 = layer.fc1;
    out.feed_forward_fc2 = layer.fc2;
    return out;
}

std::vector<float> build_relative_positional_encoding(
    int64_t hidden_size,
    int64_t frames,
    int64_t max_positions) {
    if (frames > max_positions) {
        throw std::runtime_error("Sortformer relative positional encoding exceeds max_position_embeddings");
    }
    if (hidden_size % 2 != 0) {
        throw std::runtime_error("Sortformer relative positional encoding requires even hidden size");
    }
    const int64_t pos_frames = 2 * frames - 1;
    std::vector<float> values(static_cast<size_t>(pos_frames * hidden_size), 0.0f);
    constexpr double kBase = 10000.0;
    std::vector<double> inv_freq(static_cast<size_t>(hidden_size / 2), 0.0);
    for (int64_t i = 0; i < hidden_size / 2; ++i) {
        const double exponent = static_cast<double>(2 * i) / static_cast<double>(hidden_size);
        inv_freq[static_cast<size_t>(i)] = 1.0 / std::pow(kBase, exponent);
    }
    for (int64_t pos = 0; pos < pos_frames; ++pos) {
        const int64_t position_id = frames - 1 - pos;
        for (int64_t i = 0; i < hidden_size / 2; ++i) {
            const double phase = static_cast<double>(position_id) * inv_freq[static_cast<size_t>(i)];
            const size_t base = static_cast<size_t>(pos * hidden_size + 2 * i);
            values[base] = static_cast<float>(std::sin(phase));
            values[base + 1] = static_cast<float>(std::cos(phase));
        }
    }
    return values;
}

}  // namespace

SortformerInferenceGraph::SortformerInferenceGraph(
    const core::ExecutionContext & execution,
    size_t graph_context_bytes,
    size_t layer_count)
    : prepared(execution, {"sortformer_diar", graph_context_bytes, kInferenceGraphNodes, layer_count * ggml_tensor_overhead()}) {}

int64_t sortformer_conv_valid_length(int64_t valid, int64_t kernel, int64_t stride, int64_t padding) {
    if (valid <= 0) {
        return 0;
    }
    const int64_t numerator = valid + 2 * padding - kernel;
    if (numerator < 0) {
        return 0;
    }
    return numerator / stride + 1;
}

void fill_sortformer_keep_mask(std::vector<int32_t> & mask, int64_t frames, int64_t valid_frames) {
    mask.assign(static_cast<size_t>(frames), 0);
    const int64_t clamped = std::clamp<int64_t>(valid_frames, 0, frames);
    for (int64_t i = 0; i < clamped; ++i) {
        mask[static_cast<size_t>(i)] = 1;
    }
}

void fill_sortformer_transformer_attention_mask(
    std::vector<float> & mask,
    int64_t frames,
    int64_t valid_frames) {
    mask.assign(static_cast<size_t>(frames * frames), 0.0f);
    for (int64_t q = 0; q < frames; ++q) {
        for (int64_t k = valid_frames; k < frames; ++k) {
            mask[static_cast<size_t>(q * frames + k)] = -10000.0f;
        }
    }
}

void ensure_sortformer_inference_graph(
    std::unique_ptr<SortformerInferenceGraph> & graph,
    const core::ExecutionContext & execution_context,
    const SortformerAssets & assets,
    const SortformerDiarWeights & weights,
    size_t graph_context_bytes,
    int64_t feature_frames,
    int64_t encoder_frames) {
    if (feature_frames <= 0 || encoder_frames <= 0) {
        throw std::runtime_error("Sortformer diar requires positive feature and encoder frame counts");
    }
    if (graph != nullptr &&
        graph->feature_frames == feature_frames &&
        graph->encoder_frames == encoder_frames &&
        &graph->prepared.execution() == &execution_context) {
        return;
    }

    const auto & fc = assets.model_config.fc_encoder;
    const auto & tf = assets.model_config.tf_encoder;
    const auto & head = assets.model_config.modules;

    const int64_t kernel = fc.subsampling_conv_kernel_size;
    const int64_t stride = fc.subsampling_conv_stride;
    const int64_t padding = (kernel - 1) / 2;
    const int64_t stage1_frames = conv_output_dim(feature_frames, kernel, stride, padding);
    const int64_t stage1_features = conv_output_dim(assets.feature_config.num_mel_bins, kernel, stride, padding);
    const int64_t stage2_frames = conv_output_dim(stage1_frames, kernel, stride, padding);
    const int64_t stage2_features = conv_output_dim(stage1_features, kernel, stride, padding);
    const int64_t stage3_features = conv_output_dim(stage2_features, kernel, stride, padding);

    auto next_graph = std::make_unique<SortformerInferenceGraph>(
        execution_context, graph_context_bytes, weights.conformer_layers.size());
    next_graph->feature_frames = feature_frames;
    next_graph->encoder_frames = encoder_frames;
    auto & prepared = next_graph->prepared;
    auto & ctx = prepared.build_context();

    next_graph->input = core::make_tensor(
        ctx,
        GGML_TYPE_F32,
        core::TensorShape::from_dims({1, 1, feature_frames, assets.feature_config.num_mel_bins}));
    next_graph->mask1 = core::make_tensor(ctx, GGML_TYPE_I32, core::TensorShape::from_dims({1, stage1_frames}));
    next_graph->mask2 = core::make_tensor(ctx, GGML_TYPE_I32, core::TensorShape::from_dims({1, stage2_frames}));
    next_graph->encoder_keep_mask =
        core::make_tensor(ctx, GGML_TYPE_I32, core::TensorShape::from_dims({1, encoder_frames}));
    auto pos_emb = core::make_tensor(
        ctx,
        GGML_TYPE_F32,
        core::TensorShape::from_dims({1, 2 * encoder_frames - 1, fc.hidden_size}));
    next_graph->transformer_mask = core::make_tensor(
        ctx,
        GGML_TYPE_F32,
        core::TensorShape::from_dims({encoder_frames, encoder_frames}));
    ggml_set_input(next_graph->input.tensor);
    ggml_set_input(next_graph->mask1.tensor);
    ggml_set_input(next_graph->mask2.tensor);
    ggml_set_input(next_graph->encoder_keep_mask.tensor);
    ggml_set_input(pos_emb.tensor);
    ggml_set_input(next_graph->transformer_mask.tensor);

    auto x = modules::Conv2dModule({
        1,
        fc.subsampling_conv_channels,
        kernel,
        kernel,
        static_cast<int>(stride),
        static_cast<int>(stride),
        static_cast<int>(padding),
        static_cast<int>(padding),
        1,
        1,
        true,
    }).build(ctx, next_graph->input, weights.subsampling.conv0);
    x = modules::ReluModule().build(ctx, x);
    x = modules::TimeMask4dModule().build(ctx, x, next_graph->mask1);
    x = modules::DepthwiseConv2dModule({
        fc.subsampling_conv_channels,
        kernel,
        kernel,
        static_cast<int>(stride),
        static_cast<int>(stride),
        static_cast<int>(padding),
        static_cast<int>(padding),
        1,
        1,
        true,
    }).build(ctx, x, {weights.subsampling.depthwise1_weight, weights.subsampling.depthwise1_bias});
    x = modules::Conv2dModule({
        fc.subsampling_conv_channels,
        fc.subsampling_conv_channels,
        1,
        1,
        1,
        1,
        0,
        0,
        1,
        1,
        true,
    }).build(ctx, x, weights.subsampling.pointwise1);
    x = modules::ReluModule().build(ctx, x);
    x = modules::TimeMask4dModule().build(ctx, x, next_graph->mask2);
    x = modules::DepthwiseConv2dModule({
        fc.subsampling_conv_channels,
        kernel,
        kernel,
        static_cast<int>(stride),
        static_cast<int>(stride),
        static_cast<int>(padding),
        static_cast<int>(padding),
        1,
        1,
        true,
    }).build(ctx, x, {weights.subsampling.depthwise2_weight, weights.subsampling.depthwise2_bias});
    x = modules::Conv2dModule({
        fc.subsampling_conv_channels,
        fc.subsampling_conv_channels,
        1,
        1,
        1,
        1,
        0,
        0,
        1,
        1,
        true,
    }).build(ctx, x, weights.subsampling.pointwise2);
    x = modules::ReluModule().build(ctx, x);
    x = modules::SliceModule({2, 0, encoder_frames}).build(ctx, x);
    x = modules::TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, x);
    x = core::wrap_tensor(ggml_cont(ctx.ggml, x.tensor), x.shape, GGML_TYPE_F32);
    x = modules::ReshapeModule({
        core::TensorShape::from_dims({1, encoder_frames, fc.subsampling_conv_channels * stage3_features}),
    }).build(ctx, x);
    x = modules::LinearModule(
            {fc.subsampling_conv_channels * stage3_features, fc.hidden_size, true})
            .build(ctx, x, weights.subsampling.linear);
    if (fc.scale_input) {
        x = core::wrap_tensor(ggml_scale(ctx.ggml, x.tensor, std::sqrt(static_cast<float>(fc.hidden_size))), x.shape, GGML_TYPE_F32);
    }

    const auto projection = prepared.add_graph("position_projection", 4096);
    auto & persistent = prepared.persistent_build_context();
    for (const auto & layer : weights.conformer_layers) {
        const auto projected = modules::LinearModule({fc.hidden_size, fc.hidden_size, false}).build(
            ctx, pos_emb, {layer.self_attn.pos_weight, std::nullopt});
        const auto cached = core::make_tensor(persistent, GGML_TYPE_F32, pos_emb.shape);
        ggml_build_forward_expand(prepared.graph(projection), ggml_cpy(ctx.ggml, projected.tensor, cached.tensor));

        const auto layer_weights = make_relative_block_weights(layer);
        x = modules::RelativeConformerBlockModule({
            fc.hidden_size,
            fc.num_attention_heads,
            fc.intermediate_size,
            fc.conv_kernel_size,
            1.0e-5f,
            true,
            -1,
            -1,
            0,
            core::uses_ggml_cuda_or_hip_backend(ctx.backend_type),
        }).build(
            ctx,
            x,
            std::nullopt,
            layer_weights,
            next_graph->transformer_mask,
            next_graph->encoder_keep_mask,
            next_graph->encoder_keep_mask,
            cached);
    }

    x = modules::LinearModule({head.fc_d_model, tf.hidden_size, true}).build(ctx, x, weights.head.encoder_proj);

    SortformerTransformerStackWeights transformer_weights;
    transformer_weights.layers.reserve(weights.transformer_layers.size());
    for (const auto & layer : weights.transformer_layers) {
        transformer_weights.layers.push_back(make_transformer_block_weights(layer));
    }
    x = SortformerPostNormTransformerStackModule(
            tf.hidden_size,
            tf.num_attention_heads,
            tf.intermediate_size,
            tf.num_hidden_layers,
            tf.layer_norm_eps)
            .build(ctx, x, next_graph->transformer_mask, transformer_weights);

    x = modules::ReluModule().build(ctx, x);
    x = modules::LinearModule({head.tf_d_model, head.tf_d_model, true}).build(ctx, x, weights.head.first_hidden_to_hidden);
    x = modules::ReluModule().build(ctx, x);
    x = modules::LinearModule({head.tf_d_model, head.num_speakers, true}).build(ctx, x, weights.head.single_hidden_to_spks);
    x = modules::SigmoidModule().build(ctx, x);
    next_graph->output_probabilities = x;
    ggml_set_output(next_graph->output_probabilities.tensor);

    ggml_build_forward_expand(prepared.graph(), x.tensor);
    prepared.allocate_persistent();
    prepared.allocate();
    core::write_tensor_f32(
        pos_emb, build_relative_positional_encoding(fc.hidden_size, encoder_frames, fc.max_position_embeddings));
    prepared.compute(projection);

    graph = std::move(next_graph);
}

}  // namespace engine::models::sortformer_diar
