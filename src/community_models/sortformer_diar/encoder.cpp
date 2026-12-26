#include "engine/community_models/sortformer_diar/encoder.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>

namespace engine::community_models::sortformer_diar {

namespace {

int64_t conv_output_dim(int64_t input, int64_t kernel, int64_t stride, int64_t padding) {
    return (input + 2 * padding - kernel) / stride + 1;
}

struct V2TransformerAttentionWeights {
    modules::LinearWeights query;
    modules::LinearWeights key;
    modules::LinearWeights value;
    modules::LinearWeights output;
};

struct V2TransformerBlockWeights {
    modules::NormWeights self_attention_norm;
    V2TransformerAttentionWeights self_attention;
    modules::NormWeights feed_forward_norm;
    modules::LinearWeights feed_forward_fc1;
    modules::LinearWeights feed_forward_fc2;
};

V2TransformerBlockWeights make_transformer_block_weights(
    const SortformerV2TransformerLayerWeights & layer) {
    V2TransformerBlockWeights out;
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

core::TensorValue build_v2_masked_self_attention(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const V2TransformerAttentionWeights & weights,
    const core::TensorValue & attention_mask,
    int64_t hidden_size,
    int64_t num_heads) {
    const int64_t frames = input.shape.dims[1];
    const int64_t head_dim = hidden_size / num_heads;
    const float attn_scale = 1.0f / std::sqrt(std::sqrt(static_cast<float>(head_dim)));
    auto q = modules::LinearModule({hidden_size, hidden_size, true}).build(ctx, input, weights.query);
    auto k = modules::LinearModule({hidden_size, hidden_size, true}).build(ctx, input, weights.key);
    auto v = modules::LinearModule({hidden_size, hidden_size, true}).build(ctx, input, weights.value);
    const auto head_shape = core::TensorShape::from_dims({input.shape.dims[0], frames, num_heads, head_dim});
    q = core::reshape_tensor(ctx, q, head_shape);
    k = core::reshape_tensor(ctx, k, head_shape);
    v = core::reshape_tensor(ctx, v, head_shape);
    q = modules::TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, q);
    k = modules::TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, k);
    v = modules::TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, v);
    q = core::ensure_backend_addressable_layout(ctx, q);
    k = core::ensure_backend_addressable_layout(ctx, k);
    q = core::wrap_tensor(ggml_scale(ctx.ggml, q.tensor, attn_scale), q.shape, GGML_TYPE_F32);
    k = core::wrap_tensor(ggml_scale(ctx.ggml, k.tensor, attn_scale), k.shape, GGML_TYPE_F32);
    auto scores = modules::MatMulModule().build(
        ctx, q, modules::TransposeModule({{0, 1, 3, 2}, 4}).build(ctx, k));
    auto attention = core::wrap_tensor(
        ggml_soft_max_ext(ctx.ggml, core::ensure_backend_addressable_layout(ctx, scores).tensor,
                          attention_mask.tensor, 1.0f, 0.0f),
        scores.shape,
        GGML_TYPE_F32);
    auto context = modules::MatMulModule().build(ctx, attention, v);
    context = modules::TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, context);
    context = core::ensure_backend_addressable_layout(ctx, context);
    context = core::reshape_tensor(ctx, context, core::TensorShape::from_dims({input.shape.dims[0], frames, hidden_size}));
    return modules::LinearModule({hidden_size, hidden_size, true}).build(ctx, context, weights.output);
}

core::TensorValue build_v2_transformer_stack(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const core::TensorValue & attention_mask,
    const std::vector<V2TransformerBlockWeights> & weights,
    int64_t hidden_size,
    int64_t num_heads,
    int64_t intermediate_size,
    float eps) {
    auto output = input;
    for (const auto & layer : weights) {
        auto attention = build_v2_masked_self_attention(ctx, output, layer.self_attention, attention_mask, hidden_size, num_heads);
        auto attn_norm = modules::LayerNormModule({hidden_size, eps, true, true}).build(
            ctx, modules::AddModule().build(ctx, output, attention), layer.self_attention_norm);
        auto ff = modules::LinearModule({hidden_size, intermediate_size, true}).build(ctx, attn_norm, layer.feed_forward_fc1);
        ff = modules::ReluModule().build(ctx, ff);
        ff = modules::LinearModule({intermediate_size, hidden_size, true}).build(ctx, ff, layer.feed_forward_fc2);
        output = modules::LayerNormModule({hidden_size, eps, true, true}).build(
            ctx, modules::AddModule().build(ctx, attn_norm, ff), layer.feed_forward_norm);
    }
    return output;
}

}  // namespace

int64_t sortformer_v2_conv_valid_length(int64_t valid, int64_t kernel, int64_t stride, int64_t padding) {
    if (valid <= 0) {
        return 0;
    }
    const int64_t numerator = valid + 2 * padding - kernel;
    if (numerator < 0) {
        return 0;
    }
    return numerator / stride + 1;
}

void ensure_sortformer_v2_inference_graph(
    std::unique_ptr<SortformerV2InferenceGraph> & graph,
    const core::ExecutionContext & execution_context,
    const SortformerV2Assets & assets,
    const SortformerV2Weights & weights,
    size_t graph_context_bytes,
    int64_t feature_frames,
    int64_t encoder_frames,
    int64_t state_frames) {
    if (feature_frames <= 0 || encoder_frames <= 0 || state_frames < 0 || state_frames >= encoder_frames) {
        throw std::runtime_error("Sortformer diar requires positive frame counts and a valid state prefix");
    }
    const int64_t chunk_encoder_frames = encoder_frames - state_frames;
    if (graph != nullptr &&
        graph->feature_frames == feature_frames &&
        graph->state_frames == state_frames &&
        graph->encoder_frames == encoder_frames &&
        graph->backend == execution_context.backend()) {
        return;
    }

    const auto & fc = assets.model_config.fc_encoder;
    const auto & tf = assets.model_config.tf_encoder;
    const auto & head = assets.model_config.modules;

    const int64_t kernel = fc.subsampling_conv_kernel_size;
    const int64_t stride = fc.subsampling_conv_stride;
    const int64_t padding = (kernel - 1) / 2;
    const int64_t stage1_frames = conv_output_dim(feature_frames, kernel, stride, padding);
    const int64_t stage2_frames = conv_output_dim(stage1_frames, kernel, stride, padding);

    auto next_graph = std::make_unique<SortformerV2InferenceGraph>();
    next_graph->feature_frames = feature_frames;
    next_graph->state_frames = state_frames;
    next_graph->chunk_encoder_frames = chunk_encoder_frames;
    next_graph->encoder_frames = encoder_frames;
    next_graph->backend = execution_context.backend();
    next_graph->compute_threads = std::max(1, execution_context.config().threads);

    next_graph->encoder = std::make_unique<modules::ConformerEncoderRuntime>(
        execution_context, core::PreparedGraphConfig{"sortformer_diar.encoder", graph_context_bytes,
            1024 + 256 * (weights.conformer_layers.size() + weights.transformer_layers.size())});
    auto & encoder = *next_graph->encoder;
    auto & ctx = encoder.context();
    next_graph->input = core::make_tensor(
        ctx,
        GGML_TYPE_F32,
        core::TensorShape::from_dims({1, feature_frames, assets.feature_config.num_mel_bins}));
    if (state_frames > 0) {
        next_graph->state_input = core::make_tensor(
            ctx,
            GGML_TYPE_F32,
            core::TensorShape::from_dims({1, state_frames, fc.hidden_size}));
    }
    next_graph->mask1 = core::make_tensor(ctx, GGML_TYPE_I32, core::TensorShape::from_dims({1, stage1_frames}));
    next_graph->mask2 = core::make_tensor(ctx, GGML_TYPE_I32, core::TensorShape::from_dims({1, stage2_frames}));
    next_graph->encoder_keep_mask =
        core::make_tensor(ctx, GGML_TYPE_I32, core::TensorShape::from_dims({1, encoder_frames}));
    next_graph->transformer_mask = core::make_tensor(
        ctx,
        GGML_TYPE_F32,
        core::TensorShape::from_dims({encoder_frames, encoder_frames}));
    for (const auto & input : {next_graph->input, next_graph->mask1, next_graph->mask2,
             next_graph->encoder_keep_mask, next_graph->transformer_mask}) {
        ggml_set_input(input.tensor);
    }
    if (state_frames > 0) ggml_set_input(next_graph->state_input.tensor);

    auto x = modules::DepthwiseConvSubsamplingModule({
        assets.feature_config.num_mel_bins, fc.hidden_size, fc.subsampling_conv_channels,
        static_cast<int>(kernel), static_cast<int>(stride), static_cast<int>(padding), true,
        modules::SubsamplingMaskPlacement::BetweenStages, chunk_encoder_frames,
    }).build(ctx, next_graph->input, weights.subsampling, {next_graph->mask1, next_graph->mask2});
    next_graph->chunk_embeddings = x;
    if (state_frames > 0) {
        x = modules::ConcatModule({1}).build(ctx, next_graph->state_input, x);
    }
    if (fc.scale_input) {
        x = core::wrap_tensor(ggml_scale(ctx.ggml, x.tensor, std::sqrt(static_cast<float>(fc.hidden_size))), x.shape, GGML_TYPE_F32);
    }

    x = encoder.build_relative(x, {fc.hidden_size, fc.num_attention_heads, fc.intermediate_size, fc.conv_kernel_size},
        weights.conformer_layers, {std::nullopt, next_graph->transformer_mask, next_graph->encoder_keep_mask});

    x = modules::LinearModule({head.fc_d_model, tf.hidden_size, true}).build(ctx, x, weights.head.encoder_proj);

    std::vector<V2TransformerBlockWeights> transformer_weights;
    transformer_weights.reserve(weights.transformer_layers.size());
    for (const auto & layer : weights.transformer_layers) {
        transformer_weights.push_back(make_transformer_block_weights(layer));
    }
    x = build_v2_transformer_stack(
        ctx,
        x,
        next_graph->transformer_mask,
        transformer_weights,
        tf.hidden_size,
        tf.num_attention_heads,
        tf.intermediate_size,
        tf.layer_norm_eps);

    x = modules::ReluModule().build(ctx, x);
    x = modules::LinearModule({head.tf_d_model, head.tf_d_model, true}).build(ctx, x, weights.head.first_hidden_to_hidden);
    x = modules::ReluModule().build(ctx, x);
    x = modules::LinearModule({head.tf_d_model, head.num_speakers, true}).build(ctx, x, weights.head.single_hidden_to_spks);
    x = modules::SigmoidModule().build(ctx, x);
    next_graph->output_probabilities = x;

    for (const auto & output : {next_graph->output_probabilities, next_graph->chunk_embeddings}) {
        ggml_set_output(output.tensor);
        // The streaming state reads chunk embeddings after the last consumer of this reshape.
        if (output.tensor->view_src) ggml_set_output(output.tensor->view_src);
        ggml_build_forward_expand(encoder.graph(), output.tensor);
    }
    encoder.prepare();
    encoder.initialize_positions(modules::conformer_relative_positions(
        fc.hidden_size, encoder_frames, fc.max_position_embeddings));

    graph = std::move(next_graph);
}

}  // namespace engine::community_models::sortformer_diar
