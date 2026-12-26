#include "engine/framework/modules/speech_encoders/conformer_encoder_runtime.h"
#include "engine/framework/modules/weight_binding.h"

#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/positional_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"

#include "engine/framework/debug/profiler.h"

#include <cmath>
#include <stdexcept>

namespace engine::modules {

const std::vector<float> & ConformerPositionCache::get(int64_t hidden, int64_t frames, int64_t max_frames) {
    if (frames > max_frames) throw std::invalid_argument("Conformer position limit exceeded");
    const auto key = std::make_pair(hidden, frames);
    if (const auto * hit = tables_.find(key)) return *hit;
    tables_.put(key, conformer_relative_positions(hidden, frames, max_frames, ConformerPositionMethod::Recurrent));
    return *tables_.find(key);
}

void binding::depthwise_subsampling_from_source(core::BackendWeightStore & store, const assets::TensorSource & source,
    DepthwiseConvSubsamplingWeights & weights, const std::string & first,
    const std::vector<std::pair<std::string, std::string>> & stages, int64_t channels, int64_t kernel,
    assets::TensorStorageType storage) {
    weights.input_conv = conv2d_from_source(store, source, first, storage, channels, 1, kernel, kernel, true);
    weights.stages.resize(stages.size());
    for (size_t i = 0; i < stages.size(); ++i) {
        const auto & [depthwise, pointwise] = stages[i];
        weights.stages[i].depthwise = conv2d_from_source(store, source, depthwise, storage, channels, 1, kernel, kernel, true);
        weights.stages[i].pointwise = conv2d_from_source(store, source, pointwise, storage, channels, channels, 1, 1, true);
    }
}

RelativeConformerBlockWeights binding::relative_conformer_from_source(core::BackendWeightStore & store,
    const assets::TensorSource & source, const std::string & prefix, const RelativeConformerNames & names,
    int64_t hidden, int64_t heads, int64_t intermediate, int64_t kernel,
    assets::TensorStorageType matrix, assets::TensorStorageType convolution) {
    RelativeConformerBlockWeights w;
    w.ffn1_norm = norm_from_source(store, source, prefix + names.norm_ff1, hidden);
    w.norm1 = norm_from_source(store, source, prefix + names.norm_attention, hidden);
    w.conv.norm = norm_from_source(store, source, prefix + ".norm_conv", hidden);
    w.norm2 = norm_from_source(store, source, prefix + names.norm_ff2, hidden);
    w.final_norm = norm_from_source(store, source, prefix + ".norm_out", hidden);
    w.ffn1_fc1 = linear_from_source(store, source, prefix + names.ff1 + ".linear1", matrix, intermediate, hidden, true);
    w.ffn1_fc2 = linear_from_source(store, source, prefix + names.ff1 + ".linear2", matrix, hidden, intermediate, true);
    w.ffn2_fc1 = linear_from_source(store, source, prefix + names.ff2 + ".linear1", matrix, intermediate, hidden, true);
    w.ffn2_fc2 = linear_from_source(store, source, prefix + names.ff2 + ".linear2", matrix, hidden, intermediate, true);
    auto & attn = w.self_attention;
    attn.attention = attention_from_source(store, source, prefix + names.query, prefix + names.key,
        prefix + names.value, prefix + names.output, matrix, hidden, hidden, hidden, true, true);
    attn.pos_weight = store.load_tensor(source, prefix + names.position + ".weight", matrix, {hidden, hidden});
    attn.pos_bias_u = store.load_f32_tensor(source, prefix + names.bias_u, {heads, hidden / heads});
    attn.pos_bias_v = store.load_f32_tensor(source, prefix + names.bias_v, {heads, hidden / heads});

    // A unit kernel has the same storage order as a dense projection.
    const auto pointwise = [&](const std::string & name, int64_t out) {
        return LinearWeights{store.load_tensor_as_shape(source, prefix + name + ".weight", convolution,
            {out, hidden, 1}, core::TensorShape::from_dims({out, hidden})),
            store.load_f32_tensor(source, prefix + name + ".bias", {out})};
    };
    w.conv.pointwise_in = pointwise(names.pointwise_in, 2 * hidden);
    w.conv.depthwise = depthwise_conv1d_from_source(store, source, prefix + names.depthwise,
        convolution, hidden, kernel, true);
    w.conv.depthwise_norm = batch_norm_eval_from_source(store, source, prefix + names.batch_norm, hidden, 1e-5f, convolution);
    w.conv.pointwise_out = pointwise(names.pointwise_out, hidden);
    return w;
}

core::TensorValue ConformerEncoderModule::build(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & features,
    const core::TensorValue & positions,
    const RotaryConformerConfig & config,
    const RotaryConformerWeights & weights) {
    using core::TensorShape;
    const int64_t hidden = config.hidden_size;
    const int64_t head_dim = hidden / config.heads;
    const LayerNormModule norm({hidden, 1e-5f, true, true});
    const LinearModule project({hidden, hidden, true});
    const LinearModule expand({hidden, config.intermediate_size, true});
    const LinearModule contract({config.intermediate_size, hidden, true});
    const AddModule add;
    const SiluModule silu;

    auto x = Conv1dModule({config.features, hidden, config.subsampling_kernel,
        2, static_cast<int>((config.subsampling_kernel - 1) / 2), 1, true})
        .build(ctx, features, weights.subsampling1);
    x = ReluModule().build(ctx, x);
    x = Conv1dModule({hidden, hidden, config.subsampling_kernel,
        2, static_cast<int>((config.subsampling_kernel - 1) / 2), 1, true})
        .build(ctx, x, weights.subsampling2);
    x = ReluModule().build(ctx, x);
    x = TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, x);
    const int64_t frames = x.shape.dims[1];
    const auto split_shape = TensorShape::from_dims({x.shape.at(0), frames, config.heads, head_dim});
    const auto sequence_shape = TensorShape::from_dims({x.shape.at(0), frames, hidden});

    for (const auto & w : weights.layers) {
        auto y = norm.build(ctx, x, w.ffn1_norm);
        y = expand.build(ctx, y, w.ffn1_in);
        y = silu.build(ctx, y);
        y = contract.build(ctx, y, w.ffn1_out);
        y = core::wrap_tensor(ggml_scale(ctx.ggml, y.tensor, 0.5f), y.shape, y.type);
        x = add.build(ctx, x, y);

        y = norm.build(ctx, x, w.attention_norm);
        auto rotated = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, y), split_shape);
        // Rotate the input before the Q/K projections. V stays unrotated.
        rotated = RoPEModule({head_dim, GGML_ROPE_TYPE_NEOX, config.rope_theta}).build(ctx, rotated, positions);
        rotated = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, rotated), sequence_shape);
        auto q = project.build(ctx, rotated, w.query);
        auto k = project.build(ctx, rotated, w.key);
        auto v = project.build(ctx, y, w.value);
        q = core::reshape_tensor(ctx, q, split_shape);
        k = core::reshape_tensor(ctx, k, split_shape);
        v = core::reshape_tensor(ctx, v, split_shape);
        q = TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, q);
        k = TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, k);
        v = TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, v);
        int64_t attention_dim = head_dim;
        if (config.padded_head_dim > head_dim) {
            attention_dim = config.padded_head_dim;
            const Pad2dModule pad({0, attention_dim - head_dim, 0, 0});
            q = pad.build(ctx, q);
            k = pad.build(ctx, k);
            v = pad.build(ctx, v);
            // Compensate for the padded width used by scaled dot-product attention.
            const float scale = std::sqrt(static_cast<float>(attention_dim) / head_dim);
            q = core::wrap_tensor(ggml_scale(ctx.ggml, q.tensor, scale), q.shape, q.type);
        }
        y = ScaledDotProductAttentionModule({attention_dim, config.attention}).build(ctx, q, k, v);
        if (attention_dim != head_dim) {
            y = SliceModule({3, 0, head_dim}).build(ctx, y);
        }
        y = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, y), sequence_shape);
        y = project.build(ctx, y, w.attention_out);
        x = add.build(ctx, x, y);

        y = norm.build(ctx, x, w.conv_norm);
        y = LinearModule({hidden, 2 * hidden, true}).build(ctx, y, w.pointwise_in);
        y = GLUModule({true}).build(ctx, y);
        y = TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, y);
        y = DepthwiseConv1dModule({hidden, config.conv_kernel, 1,
            static_cast<int>((config.conv_kernel - 1) / 2), 1, true}).build(ctx, y, w.depthwise);
        y = TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, y);
        y = norm.build(ctx, y, w.depthwise_norm);
        y = silu.build(ctx, y);
        y = project.build(ctx, y, w.pointwise_out);
        x = add.build(ctx, x, y);

        y = norm.build(ctx, x, w.ffn2_norm);
        y = expand.build(ctx, y, w.ffn2_in);
        y = silu.build(ctx, y);
        y = contract.build(ctx, y, w.ffn2_out);
        y = core::wrap_tensor(ggml_scale(ctx.ggml, y.tensor, 0.5f), y.shape, y.type);
        x = add.build(ctx, x, y);
        x = norm.build(ctx, x, w.output_norm);
    }
    return x;
}


std::vector<float> conformer_relative_positions(int64_t hidden, int64_t frames,
    int64_t max_frames, ConformerPositionMethod method) {
    if (hidden <= 0 || hidden % 2 != 0 || frames <= 0 || frames > max_frames)
        throw std::invalid_argument("Invalid Conformer relative position dimensions");
    std::vector<float> values(static_cast<size_t>((2 * frames - 1) * hidden));
    // Compute the frequencies once. The direct table is symmetric about zero.
    if (method == ConformerPositionMethod::Sinusoidal) {
        for (int64_t i = 0; i < hidden; i += 2) {
            const double frequency = 1.0 / std::pow(10000.0, static_cast<double>(i) / hidden);
            for (int64_t t = 0; t < frames; ++t) {
                const auto a = (frames - 1 - t) * hidden + i;
                const auto b = (frames - 1 + t) * hidden + i;
                values[a] = static_cast<float>(std::sin(t * frequency));
                values[a + 1] = static_cast<float>(std::cos(t * frequency));
                if (t) {
                    values[b] = -values[a];
                    values[b + 1] = values[a + 1];
                }
            }
        }
        return values;
    }
    for (int64_t i = 0; i < hidden; i += 2) {
        const long double frequency = 1.0L / std::pow(10000.0L, static_cast<long double>(i) / hidden);
        const auto ds = std::sin(frequency), dc = std::cos(frequency);
        auto sn = std::sin((frames - 1) * frequency), cs = std::cos((frames - 1) * frequency);
        for (int64_t t = 0; t < 2 * frames - 1; ++t) {
            values[t * hidden + i] = static_cast<float>(sn);
            values[t * hidden + i + 1] = static_cast<float>(cs);
            const auto next = sn * dc - cs * ds;
            cs = cs * dc + sn * ds;
            sn = next;
        }
    }
    return values;
}

core::TensorValue ConformerEncoderModule::build(core::ModuleBuildContext & ctx, core::TensorValue x,
    const ConformerBlockConfig & config, const std::vector<RelativeConformerBlockWeights> & layers,
    const ConformerEncoderInputs & inputs, const std::vector<core::TensorValue> & projected_positions) {
    auto block_config = config;
    // GGML CUDA unary operations require contiguous gate inputs.
    if (core::uses_ggml_cuda_or_hip_backend(ctx.backend_type)) block_config.contiguous_glu_gate = true;
    const RelativeConformerBlockModule block(block_config);
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto projected = projected_positions.empty()
            ? std::nullopt : std::optional<core::TensorValue>(projected_positions.at(i));
        x = block.build(ctx, x, inputs.positions, layers[i], inputs.attention_mask,
            inputs.keep_mask, inputs.keep_mask, projected);
    }
    return x;
}

ConformerEncoderRuntime::ConformerEncoderRuntime(const core::ExecutionContext & execution,
    core::PreparedGraphConfig config) : graph_(execution, std::move(config)) {}

core::TensorValue ConformerEncoderRuntime::project_positions(const core::TensorValue & weight, int64_t key_frames) {
    const auto hidden = weight.shape.last_dim();
    auto dst = core::make_tensor(context(), GGML_TYPE_F32,
        core::TensorShape::from_dims({1, 2 * key_frames - 1, hidden}));
    // The position producer writes once. Keep the destination live across every replay.
    ggml_set_input(dst.tensor);
    ggml_set_output(dst.tensor);
    projections_.push_back(weight);
    destinations_.push_back(dst);
    return dst;
}

core::TensorValue ConformerEncoderRuntime::build_relative(core::TensorValue x, const ConformerBlockConfig & config,
    const std::vector<RelativeConformerBlockWeights> & layers, const ConformerEncoderInputs & inputs) {
    if (!inputs.positions) {
        for (const auto & layer : layers)
            project_positions(layer.self_attention.pos_weight, x.shape.at(1));
    }
    return ConformerEncoderModule::build(context(), x, config, layers, inputs, destinations_);
}

void ConformerEncoderRuntime::prepare(const core::TensorValue & output,
    const std::optional<runtime::GraphOptimizationOptions> & optimization) {
    ggml_set_output(output.tensor);
    ggml_build_forward_expand(graph(), output.tensor);
    prepare(optimization);
}

void ConformerEncoderRuntime::prepare(const std::optional<runtime::GraphOptimizationOptions> & optimization) {
    if (!projections_.empty()) optimization_ = optimization;
    if (optimization) {
        const auto report = runtime::optimize_graph(*graph(), *optimization);
        debug::trace_log_scalar(graph_.label() + ".graph_optimizer.nodes_before", report.nodes_before);
        debug::trace_log_scalar(graph_.label() + ".graph_optimizer.nodes_after", report.nodes_after);
    }
    graph_.allocate();
}

void ConformerEncoderRuntime::initialize_positions(const std::vector<float> & table) {
    // The main graph owns the projected inputs. A short-lived graph writes to
    // them directly, so no duplicate projection buffer survives construction.
    const auto & shape = destinations_.at(0).shape;
    const int64_t hidden = shape.last_dim();
    const size_t nodes = 32 + 16 * projections_.size();
    core::PreparedGraph producer(graph_.execution(), {graph_.label() + ".positions",
        ggml_graph_overhead_custom(nodes, false) + nodes * ggml_tensor_overhead(), nodes});
    auto & ctx = producer.build_context();
    const auto positions = core::make_tensor(ctx, GGML_TYPE_F32, shape);
    ggml_set_input(positions.tensor);
    for (size_t i = 0; i < projections_.size(); ++i) {
        auto projected = LinearModule({hidden, hidden, false}).build(ctx, positions, {projections_[i], std::nullopt});
        ggml_build_forward_expand(producer.graph(), ggml_cpy(ctx.ggml, projected.tensor, destinations_[i].tensor));
    }
    if (optimization_) {
        auto options = *optimization_;
        options.elide_metadata_only_ops = false;
        runtime::optimize_graph(*producer.graph(), options);
    }
    producer.allocate();
    const auto upload_ms = debug::measure_ms([&] { core::write_tensor_f32(positions, table); });
    const auto compute_ms = debug::measure_ms([&] { producer.compute(); });
    debug::timing_log_scalar(graph_.label() + ".pos_upload_ms", upload_ms);
    debug::timing_log_scalar(graph_.label() + ".pos_compute_ms", compute_ms);
    projections_.clear();
    destinations_.clear();
}

void ConformerEncoderRuntime::reset() {
    graph_.reset();
    projections_.clear();
    destinations_.clear();
    optimization_.reset();
}

}  // namespace engine::modules
