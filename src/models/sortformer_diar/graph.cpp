#include "engine/models/sortformer_diar/graph.h"

#include "engine/framework/core/backend.h"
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

int64_t conv_output_dim(int64_t input, int64_t kernel, int64_t stride, int64_t padding) {
    return (input + 2 * padding - kernel) / stride + 1;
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

}  // namespace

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

    auto next_graph = std::make_unique<SortformerInferenceGraph>();
    next_graph->feature_frames = feature_frames;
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

    auto x = modules::DepthwiseConvSubsamplingModule({
        assets.feature_config.num_mel_bins, fc.hidden_size, fc.subsampling_conv_channels,
        static_cast<int>(kernel), static_cast<int>(stride), static_cast<int>(padding), true,
        modules::SubsamplingMaskPlacement::BetweenStages, encoder_frames,
    }).build(ctx, next_graph->input, weights.subsampling, {next_graph->mask1, next_graph->mask2});
    if (fc.scale_input) {
        x = core::wrap_tensor(ggml_scale(ctx.ggml, x.tensor, std::sqrt(static_cast<float>(fc.hidden_size))), x.shape, GGML_TYPE_F32);
    }

    x = encoder.build_relative(x, {fc.hidden_size, fc.num_attention_heads, fc.intermediate_size, fc.conv_kernel_size},
        weights.conformer_layers, {std::nullopt, next_graph->transformer_mask, next_graph->encoder_keep_mask});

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

    encoder.prepare(next_graph->output_probabilities);
    encoder.initialize_positions(modules::conformer_relative_positions(
        fc.hidden_size, encoder_frames, fc.max_position_embeddings));

    graph = std::move(next_graph);
}

}  // namespace engine::models::sortformer_diar
