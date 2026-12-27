#include "engine/framework/modules/speaker_encoders/campplus_encoder_runtime.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/deferred_tensor_writer.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

namespace engine::modules {
namespace {

using core::TensorShape;
using core::TensorValue;
using assets::TensorStorageType;

constexpr std::array<size_t, 3> kBlockDepths{12, 24, 16};

struct ResidualBlock {
    Conv2dWeights first, second;
    std::optional<Conv2dWeights> shortcut;
};

struct DenseLayer {
    ChannelAffineWeights input_norm;
    PointwiseConv1dWeights bottleneck;
    std::optional<ChannelAffineWeights> local_norm;
    Conv1dWeights local;
    PointwiseConv1dWeights reduce, expand;
};

struct DenseBlock {
    std::vector<DenseLayer> layers;
    ChannelAffineWeights norm;
    PointwiseConv1dWeights transition;
    int dilation;
};

// Keep the checkpoint's multiply-by-reciprocal rounding. Unfolded TDNN
// normalizations evaluate mean * gamma * inv in that order.
ChannelAffineWeights bind_norm(core::BackendWeightStore & store, const assets::TensorSource & source,
                               const std::string & name, int64_t channels) {
    auto scale = source.require_f32(name + ".weight", {channels});
    auto bias = source.require_f32(name + ".bias", {channels});
    const auto mean = source.require_f32(name + ".running_mean", {channels});
    const auto variance = source.require_f32(name + ".running_var", {channels});
    for (size_t i = 0; i < scale.size(); ++i) {
        const float inv = 1.0F / std::sqrt(variance[i] + 1.0e-5F);
        bias[i] -= mean[i] * scale[i] * inv;
        scale[i] *= inv;
    }
    const auto shape = TensorShape::from_dims({1, channels, 1});
    return {store.make_f32(shape, std::move(scale)), store.make_f32(shape, std::move(bias))};
}

// Fold before uploading. The embedding projection has no learned affine terms.
template<class Conv>
Conv bind_folded(core::BackendWeightStore & store, const assets::TensorSource & source,
                 const std::string & name, const std::string & norm, const std::vector<int64_t> & dims,
                 const TensorShape & shape, TensorStorageType type, bool affine = true) {
    const auto channels = dims.front();
    auto values = source.require_f32(name + ".weight", dims);
    const auto mean = source.require_f32(norm + ".running_mean", {channels});
    const auto variance = source.require_f32(norm + ".running_var", {channels});
    const auto gamma = affine ? source.require_f32(norm + ".weight", {channels}) : std::vector<float>(channels, 1);
    auto bias = affine ? source.require_f32(norm + ".bias", {channels}) : std::vector<float>(channels, 0);
    const size_t width = values.size() / channels;
    for (size_t i = 0; i < bias.size(); ++i) {
        const float scale = gamma[i] * (1.0F / std::sqrt(variance[i] + 1.0e-5F));
        bias[i] -= mean[i] * scale;
        for (size_t j = 0; j < width; ++j) values[i * width + j] *= scale;
    }
    return {store.make_from_f32(shape, type, std::move(values)),
            store.make_f32(TensorShape::from_dims({channels}), std::move(bias))};
}

TensorValue normalized_relu(core::ModuleBuildContext & ctx, TensorValue x, const ChannelAffineWeights & norm) {
    // Broadcast per channel without materializing two full-size repeats.
    auto * scaled = ggml_mul(ctx.ggml, x.tensor, norm.scale.tensor);
    auto * shifted = ggml_add(ctx.ggml, scaled, norm.bias.tensor);
    return ReluModule{}.build(ctx, core::wrap_tensor(shifted, x.shape, GGML_TYPE_F32));
}

TensorValue project(core::ModuleBuildContext & ctx, TensorValue x, const PointwiseConv1dWeights & weights) {
    auto y = PointwiseConv1dModule({x.shape.dims[1], weights.weight.shape.dims[0],
        weights.bias.has_value(), PointwiseConv1dImpl::Linear}).build(ctx, x, weights);
    return core::ensure_backend_addressable_layout(ctx, y);
}

}  // namespace

struct CampplusEncoderRuntime::Weights {
    core::BackendWeightStore store;
    Conv2dWeights head, downsample;
    std::array<ResidualBlock, 4> residuals;
    Conv1dWeights tdnn;
    std::array<DenseBlock, kBlockDepths.size()> blocks;
    std::optional<ChannelAffineWeights> output_norm;
    PointwiseConv1dWeights embedding;

    Weights(const assets::TensorSource & source, const core::ExecutionContext & execution,
            const CampplusEncoderConfig & config, const CampplusEncoderOptions & options)
        : store(execution.backend(), execution.backend_type(), "campplus.weights", 4 * 1024 * 1024) {
        const bool fused = options.weight_layout == CampplusEncoderWeightLayout::Fused;
        const auto prefix = options.tensor_prefix.empty() ? std::string{} : options.tensor_prefix + ".";
        const auto head_prefix = prefix + "head.";
        const auto conv2d = [&](const std::string & name, const std::string & norm, int64_t in, int64_t k) {
            if (fused) return binding::conv2d_from_source(store, source, head_prefix + name,
                TensorStorageType::F32, 32, in, k, k, true);
            return bind_folded<Conv2dWeights>(store, source, head_prefix + name, head_prefix + norm,
                {32, in, k, k}, TensorShape::from_dims({32, in, k, k}), TensorStorageType::F32);
        };
        head = conv2d("conv1", "bn1", 1, 3);
        downsample = conv2d("conv2", "bn2", 32, 3);
        for (size_t i = 0; i < residuals.size(); ++i) {
            auto & block = residuals[i];
            const auto p = "layer" + std::to_string(i / 2 + 1) + "." + std::to_string(i % 2) + ".";
            block.first = conv2d(p + "conv1", p + "bn1", 32, 3);
            block.second = conv2d(p + "conv2", p + "bn2", 32, 3);
            if (i % 2 == 0) block.shortcut = conv2d(p + "shortcut.0", p + "shortcut.1", 32, 1);
        }

        const auto base = prefix + "xvector.";
        const auto name = base + "tdnn.linear";
        tdnn = fused ? binding::conv1d_from_source(store, source, name, TensorStorageType::F32,
                            128, 320, 5, source.has_tensor(name + ".bias"))
                     : bind_folded<Conv1dWeights>(store, source, name, base + "tdnn.nonlinear.batchnorm",
                            {128, 320, 5}, TensorShape::from_dims({128, 320, 5}), TensorStorageType::F32);
        // These projections historically use F32 unless explicitly overridden.
        const auto type = options.projection_type == TensorStorageType::Native
            ? TensorStorageType::F32 : options.projection_type;
        const auto projection = [&](const std::string & prefix, int64_t in, int64_t out, bool bias) {
            PointwiseConv1dWeights w;
            w.weight = store.load_tensor_as_shape(source, prefix + ".weight", type, {out, in, 1},
                                                  TensorShape::from_dims({out, in}));
            if (bias || (fused && source.has_tensor(prefix + ".bias")))
                w.bias = store.load_f32_tensor(source, prefix + ".bias", {out});
            return w;
        };
        int64_t channels = 128;
        for (size_t i = 0; i < blocks.size(); ++i) {
            auto & block = blocks[i];
            block.dilation = i == 0 ? 1 : 2;
            const auto id = std::to_string(i + 1);
            block.layers.resize(kBlockDepths[i]);
            int index = 0;
            for (auto & layer : block.layers) {
                const auto p = base + "block" + id + ".tdnnd" + std::to_string(++index);
                layer.input_norm = bind_norm(store, source, p + ".nonlinear1.batchnorm", channels);
                layer.bottleneck = projection(p + ".linear1", channels, 128, false);
                if (!fused) layer.local_norm = bind_norm(store, source, p + ".nonlinear2.batchnorm", 128);
                layer.local = binding::conv1d_from_source(store, source, p + ".cam_layer.linear_local",
                                                         TensorStorageType::F32, 32, 128, 3, false);
                layer.reduce = projection(p + ".cam_layer.linear1", 128, 64, true);
                layer.expand = projection(p + ".cam_layer.linear2", 64, 32, true);
                channels += 32;
            }
            const auto p = base + "transit" + id;
            block.norm = bind_norm(store, source, p + ".nonlinear.batchnorm", channels);
            block.transition = projection(p + ".linear", channels, channels / 2, false);
            channels /= 2;
        }
        if (!fused) output_norm = bind_norm(store, source, base + "out_nonlinear.batchnorm", channels);
        embedding = bind_folded<PointwiseConv1dWeights>(store, source, base + "dense.linear",
            base + "dense.nonlinear.batchnorm", {config.embedding_size, 2 * channels, 1},
            TensorShape::from_dims({config.embedding_size, 2 * channels}), type, false);
        store.upload();
    }
};

struct CampplusEncoderRuntime::Graph {
    core::PreparedGraph plan;
    int64_t frames;
    TensorValue input, output;

    static core::PreparedGraphConfig plan_config(const CampplusEncoderConfig & config, int64_t frames) {
        size_t nodes = 16384;
        if (config.segment_mean == CampplusSegmentMean::IncludePadding) {
            // Each CAM layer slices, reduces, repeats and joins each segment.
            const size_t segments = 1 + (frames - 1) / 2 / config.segment_frames;
            size_t required = 8192;
            for (const auto depth : kBlockDepths) required += depth * 8 * segments;
            nodes = std::max(nodes, required);
        }
        return {"campplus", nodes * 1024, nodes};
    }

    Graph(const CampplusEncoderRuntime & runtime, int64_t count)
        : plan(runtime.execution_, plan_config(runtime.config_, count)), frames(count) {
        const auto & config = runtime.config_;
        const auto & w = *runtime.weights_;
        auto & ctx = plan.build_context();
        input = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, 1, config.feat_dim, frames}));
        ggml_set_input(input.tensor);

        const auto conv = [&](TensorValue x, const Conv2dWeights & weights, int stride) {
            const auto k = weights.weight.shape.dims[2];
            const int pad = static_cast<int>(k / 2);
            auto y = Conv2dModule({x.shape.dims[1], 32, k, k, stride, 1, pad, pad, 1, 1, false})
                .build(ctx, x, weights);
            // Keep the bias scalar per channel even for long references.
            auto bias = core::reshape_tensor(ctx, *weights.bias, TensorShape::from_dims({1, 32, 1, 1}));
            return core::wrap_tensor(ggml_add(ctx.ggml, y.tensor, bias.tensor), y.shape, GGML_TYPE_F32);
        };
        const ReluModule relu;
        auto x = relu.build(ctx, conv(input, w.head, 1));
        for (const auto & block : w.residuals) {
            auto h = relu.build(ctx, conv(x, block.first, block.shortcut ? 2 : 1));
            h = conv(h, block.second, 1);
            if (block.shortcut) x = conv(x, *block.shortcut, 2);
            x = relu.build(ctx, AddModule{}.build(ctx, h, x));
        }
        x = relu.build(ctx, conv(x, w.downsample, 2));
        x = core::reshape_tensor(ctx, x, TensorShape::from_dims({1, 320, frames}));
        x = relu.build(ctx, Conv1dModule({320, 128, 5, 2, 2, 1, w.tdnn.bias.has_value()}).build(ctx, x, w.tdnn));

        const auto steps = x.shape.dims[2];
        const auto width = config.segment_frames;
        const auto segments = (steps + width - 1) / width;
        const auto padded = segments * width;
        core::DeferredTensorWriter constants;
        TensorValue correction;
        if (steps != padded && config.segment_mean == CampplusSegmentMean::ValidFrames) {
            std::vector<float> scales(segments, 1.0F);
            scales.back() = static_cast<float>(width) / static_cast<float>(steps % width);
            correction = constants.make_f32_tensor(ctx, TensorShape::from_dims({1, 1, segments}), scales);
            // Protect shared constants from scratch reuse across layers and executions.
            ggml_set_input(correction.tensor);
            ggml_set_output(correction.tensor);
        }
        const ReduceMeanModule mean({2});
        const auto segment_mean = [&](TensorValue h) {
            if (config.segment_mean == CampplusSegmentMean::IncludePadding) {
                // Average real frames before scaling the last segment. Reducing
                // zero-padded frames changes rounding and can alter generated tokens.
                TensorValue result;
                for (int64_t begin = 0; begin < steps; begin += width) {
                    const auto length = std::min(width, steps - begin);
                    auto part = SliceModule({2, begin, length}).build(ctx, h);
                    auto value = mean.build(ctx, part);
                    if (length != width)
                        value.tensor = ggml_scale(ctx.ggml, value.tensor, float(length) / float(width));
                    auto repeated = RepeatModule({part.shape}).build(ctx, value);
                    result = result.valid() ? ConcatModule({2}).build(ctx, result, repeated) : repeated;
                }
                return result;
            }
            auto * data = h.tensor;
            if (steps != padded) data = ggml_pad(ctx.ggml, data, static_cast<int>(padded - steps), 0, 0, 0);
            auto * pooled = ggml_pool_2d(ctx.ggml, data, GGML_OP_POOL_AVG, width, 1, width, 1, 0, 0);
            if (correction.valid()) pooled = ggml_mul(ctx.ggml, pooled, correction.tensor);
            auto avg = core::wrap_tensor(pooled, TensorShape::from_dims({1, 128, segments}), GGML_TYPE_F32);
            auto expanded = Interpolate1dModule({padded}).build(ctx, avg);
            if (steps != padded) expanded = SliceModule({2, 0, steps}).build(ctx, expanded);
            return core::ensure_backend_addressable_layout(ctx, expanded);
        };
        const auto context = [&](TensorValue h) {
            auto expanded = segment_mean(h);
            auto global = mean.build(ctx, h);
            return core::wrap_tensor(ggml_add(ctx.ggml, expanded.tensor, global.tensor), h.shape, GGML_TYPE_F32);
        };
        for (const auto & block : w.blocks) {
            const Conv1dModule local({128, 32, 3, 1, block.dilation, block.dilation, false});
            for (const auto & layer : block.layers) {
                auto h = project(ctx, normalized_relu(ctx, x, layer.input_norm), layer.bottleneck);
                h = layer.local_norm ? normalized_relu(ctx, h, *layer.local_norm) : relu.build(ctx, h);
                auto features = local.build(ctx, h, layer.local);
                auto gate = relu.build(ctx, project(ctx, context(h), layer.reduce));
                gate = SigmoidModule{}.build(ctx, project(ctx, gate, layer.expand));
                x = ConcatModule({1}).build(ctx, x, MulModule{}.build(ctx, features, gate));
            }
            x = project(ctx, normalized_relu(ctx, x, block.norm), block.transition);
        }

        x = w.output_norm ? normalized_relu(ctx, x, *w.output_norm) : relu.build(ctx, x);
        auto mu = mean.build(ctx, x);
        auto centered = core::wrap_tensor(ggml_sub(ctx.ggml, x.tensor, mu.tensor), x.shape, GGML_TYPE_F32);
        auto var = mean.build(ctx, MulModule{}.build(ctx, centered, centered));
        if (steps > 1) var.tensor = ggml_scale(ctx.ggml, var.tensor, float(steps) / float(steps - 1));
        if (config.stats_variance_floor > 0)
            var.tensor = ggml_clamp(ctx.ggml, var.tensor, config.stats_variance_floor, std::numeric_limits<float>::infinity());
        auto stats = ConcatModule({1}).build(ctx, mu, SqrtModule{}.build(ctx, var));
        output = project(ctx, stats, w.embedding);
        ggml_set_output(output.tensor);
        ggml_build_forward_expand(plan.graph(), output.tensor);
        plan.allocate();
        constants.flush();
    }
};

CampplusEncoderRuntime::CampplusEncoderRuntime(const assets::TensorSource & source,
    const core::ExecutionContext & execution, CampplusEncoderConfig config, CampplusEncoderOptions options)
    : execution_(execution), config_(config) {
    if (config.feat_dim != 80 || config.embedding_size <= 0 || config.segment_frames <= 0 ||
        config.stats_variance_floor < 0)
        throw std::invalid_argument("Invalid CAMPPlus encoder configuration");
    weights_ = std::make_unique<Weights>(source, execution, config, options);
    source.release_storage();
}

CampplusEncoderRuntime::~CampplusEncoderRuntime() = default;

CampplusEncoderOutputs CampplusEncoderRuntime::embed_from_features(
    const std::vector<float> & features, int64_t frames, int64_t dims) const {
    if (dims != config_.feat_dim || frames <= 0 || features.size() != static_cast<size_t>(frames) * dims)
        throw std::invalid_argument("CAMPPlus feature shape mismatch");
    std::vector<float> channels_first(features.size());
    for (int64_t t = 0; t < frames; ++t)
        for (int64_t d = 0; d < dims; ++d)
            channels_first[d * frames + t] = features[t * dims + d];

    std::lock_guard<std::mutex> lock(mutex_);
    if (!graph_ || graph_->frames != frames) {
        graph_.reset();
        graph_ = std::make_unique<Graph>(*this, frames);
    }
    core::write_tensor_f32(graph_->input, channels_first);
    graph_->plan.compute();
    return {core::read_tensor_f32(graph_->output.tensor), config_.embedding_size};
}

void CampplusEncoderRuntime::release_runtime_graphs() {
    std::lock_guard<std::mutex> lock(mutex_);
    graph_.reset();
}

size_t CampplusEncoderRuntime::cached_graph_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return graph_ ? 1 : 0;
}

}  // namespace engine::modules
