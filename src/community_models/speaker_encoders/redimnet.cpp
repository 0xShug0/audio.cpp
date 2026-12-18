#include "graph.h"
#include "engine/framework/modules/streaming_conv_modules.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <optional>
#include <tuple>

namespace engine::community_models::speaker_encoders {
namespace {
using namespace modules;

struct SpatialBlock {
    Conv2dWeights dw1, pw1, dw2, pw2;
    NormWeights affine;
};

struct TemporalBlock {
    DepthwiseConv1dWeights depthwise;
    NormWeights affine;
    LinearWeights projection;
};

struct Stage {
    int channels, groups, stride, dim;
    Conv2dWeights down;
    std::vector<SpatialBlock> spatial;
    std::optional<Conv2dWeights> project;
    LinearWeights reduce, expand;
    NormWeights norm, attention_norm, ff_norm;
    std::array<TemporalBlock, 4> temporal;
    LinearWeights query, key, value, output;
    FeedForwardWeights ff;
};

struct ReDimNet final : Encoder {
    std::vector<float> pre;
    TensorValue real, imag, mel;
    Conv2dWeights stem, final;
    NormWeights norm, pool_norm;
    std::array<Stage, 6> stages;
    std::array<std::vector<TensorValue>, 7> mixes;
    LinearWeights pool1, pool2;

    std::vector<float> features(const std::vector<float> & mono) const override {
        // Reflect one sample for pre-emphasis, then zero-pad both ends by 80.
        std::vector<float> padded(mono.size() + 160);
        for (size_t i = 0; i < mono.size(); ++i)
            padded[i + 80] = pre[0] * mono[i ? i - 1 : 1] + pre[1] * mono[i];
        const auto n = (padded.size() - 400) / 160 + 1;
        std::vector<float> frames(n * 400);
        for (size_t i = 0; i < n; ++i)
            std::copy_n(padded.data() + i * 160, 400, frames.data() + i * 400);
        return frames;
    }
    TensorValue build(ModuleBuildContext & ctx, const TensorValue & input) const override;
};

// A 1x1 filter acts independently at every flattened frequency/time position.
TensorValue pointwise(ModuleBuildContext & ctx, const TensorValue & x, const Conv2dWeights & weights) {
    const auto [batch, in, freq, time] = x.shape.dims;
    const auto out = weights.weight.shape.at(0);
    auto input = reshape_tensor(ctx, x, TensorShape::from_dims({batch, in, freq * time}));
    auto kernel = reshape_tensor(ctx, weights.weight, TensorShape::from_dims({out, in}));
    PointwiseConv1dConfig config{in, out};
    config.quant = true;  // Select the matrix projection path. Weights and activations stay FP32.
    auto y = PointwiseConv1dModule(config).build(ctx, input, {kernel, weights.bias});
    return reshape_tensor(ctx, ensure_backend_addressable_layout(ctx, y), TensorShape::from_dims({batch, out, freq, time}));
}

TensorValue temporal_stage(ModuleBuildContext & ctx, const TensorValue & x, const Stage & s) {
    const auto t = x.shape.last_dim();
    const int dim = s.dim, d = dim / 4;
    const LayerNormModule norm({dim, 1e-6f});
    const LinearModule projection({dim, dim});
    const ResidualAddModule residual;
    const TransposeModule transpose({{1, 0}, 2});
    const AddModule bias(false, true);
    auto y = LinearModule({4608, dim}).build(ctx, transpose.build(ctx, x), s.reduce);
    y = norm.build(ctx, y, s.norm);
    for (const auto & block : s.temporal) {
        const int k = block.depthwise.weight.shape.last_dim();
        auto channels = ensure_backend_addressable_layout(ctx, transpose.build(ctx, y));
        channels = reshape_tensor(ctx, channels, TensorShape::from_dims({1, dim, t}));
        // Broadcast after transpose to avoid materializing a repeated channel bias.
        auto dw = DepthwiseConv1dModule({dim, k, 1, k / 2, 1, false}).build(ctx, channels, block.depthwise);
        dw = reshape_tensor(ctx, dw, TensorShape::from_dims({dim, t}));
        auto z = bias.build(ctx, transpose.build(ctx, dw), *block.depthwise.bias);
        z = MulModule(true).build(ctx, z, *block.affine.weight);
        z = bias.build(ctx, z, *block.affine.bias);
        y = residual.build(ctx, y, projection.build(ctx, GeluModule().build(ctx, z), block.projection));
    }

    // The export scales Q before the dot product. Explicit SDPA would also scale the score matrix.
    const TransposeModule split_heads({{1, 0, 2}, 3});
    auto heads = [&](const LinearWeights & weights) {
        auto h = projection.build(ctx, y, weights);
        h = reshape_tensor(ctx, h, TensorShape::from_dims({t, 4, d}));
        return ensure_backend_addressable_layout(ctx, split_heads.build(ctx, h));
    };
    auto q = ScaleBiasModule({1.f / std::sqrt(float(d))}).build(ctx, heads(s.query));
    auto kt = TransposeModule({{0, 2, 1}, 3}).build(ctx, heads(s.key));
    auto scores = SoftmaxModule().build(ctx, MatMulModule().build(ctx, q, kt));
    auto context = MatMulModule().build(ctx, scores, heads(s.value));
    auto merged = ensure_backend_addressable_layout(ctx, split_heads.build(ctx, context));
    auto projected = projection.build(ctx, reshape_tensor(ctx, merged, y.shape), s.output);
    y = norm.build(ctx, residual.build(ctx, y, projected), s.attention_norm);
    auto ff = FeedForwardGeluModule({dim, dim}).build(ctx, y, s.ff);
    y = norm.build(ctx, residual.build(ctx, y, ff), s.ff_norm);
    auto expanded = LinearModule({dim, 4608}).build(ctx, y, s.expand);
    return residual.build(ctx, x, ensure_backend_addressable_layout(ctx, transpose.build(ctx, expanded)));
}

TensorValue ReDimNet::build(ModuleBuildContext & ctx, const TensorValue & input) const {
    const TransposeModule transpose({{1, 0}, 2});
    const TransposeModule swap_spatial({{0, 2, 1, 3}, 4});
    const ReluModule relu;
    const AddModule bias(false, true);
    const MulModule scale(true);
    const ConcatModule concat({0});
    auto spectrum = [&](const TensorValue & kernel) {
        auto matrix = reshape_tensor(ctx, kernel, TensorShape::from_dims({256, 400}));
        auto bins = LinearModule({400, 256, false}).build(ctx, input, {matrix, std::nullopt});
        return MulModule().build(ctx, bins, bins);
    };
    auto power = AddModule().build(ctx, spectrum(real), spectrum(imag));
    power.tensor = ggml_clamp(ctx.ggml, power.tensor, 1e-8f, 1e8f);
    auto bands = LinearModule({256, 72, false}).build(ctx, power, {mel, std::nullopt});
    bands.tensor = ggml_clamp(ctx.ggml, bands.tensor, 1e-8f, 1e8f);
    auto logmel = ScaleBiasModule({1, 1e-8f}).build(ctx, bands);
    logmel.tensor = ggml_log(ctx.ggml, logmel.tensor);
    logmel = ensure_backend_addressable_layout(ctx, transpose.build(ctx, logmel));
    auto avg = ReduceMeanModule({-1}).build(ctx, logmel);
    auto offset = RepeatModule({logmel.shape}).build(ctx, avg);
    auto centered = core::wrap_tensor(ggml_sub(ctx.ggml, logmel.tensor, offset.tensor), logmel.shape);
    // Center before cropping to the multiple of four required by the time strides.
    const auto t = input.shape.at(0) / 4 * 4;
    auto crop = ensure_backend_addressable_layout(ctx, SliceModule({1, 0, t}).build(ctx, centered));
    auto grid = reshape_tensor(ctx, crop, TensorShape::from_dims({1, 1, 72, t}));
    auto rows = reshape_tensor(ctx, project_patches(ctx, grid, stem), TensorShape::from_dims({64, t * 72}));
    auto normalized = LayerNormModule({64, 1e-6f}).build(ctx, transpose.build(ctx, rows), norm);
    auto first = ensure_backend_addressable_layout(ctx, transpose.build(ctx, normalized));
    first = reshape_tensor(ctx, first, TensorShape::from_dims({1, 64, 72, t}));
    std::array<TensorValue, 7> skips;
    skips[0] = reshape_tensor(ctx, ensure_backend_addressable_layout(ctx, swap_spatial.build(ctx, first)),
                              TensorShape::from_dims({4608, t}));
    auto mix = [&](size_t index, int channels) {
        TensorValue result;
        for (size_t j = 0; j <= index; ++j) {
            auto weight = reshape_tensor(ctx, mixes[index][j], TensorShape::from_dims({4608, 1}));
            auto term = scale.build(ctx, skips[j], weight);
            result = result.valid() ? AddModule().build(ctx, result, term) : term;
        }
        auto spatial = reshape_tensor(ctx, result, TensorShape::from_dims({1, 4608 / channels, channels, t}));
        return ensure_backend_addressable_layout(ctx, swap_spatial.build(ctx, spatial));
    };
    for (size_t i = 0; i < stages.size(); ++i) {
        const auto & s = stages[i];
        auto x = project_patches(ctx, mix(i, s.channels), s.down, 1, s.groups);
        const auto width = x.shape.at(1);
        const auto affine_shape = TensorShape::from_dims({1, width, 1, 1});
        const DepthwiseConv2dModule depthwise({width, 3, 3, 1, 1, 1, 1, 1, 1, false});
        for (const auto & block : s.spatial) {
            auto dw1 = depthwise.build(ctx, x, block.dw1);
            auto y = relu.build(ctx, pointwise(ctx, dw1, block.pw1));
            y = scale.build(ctx, y, reshape_tensor(ctx, *block.affine.weight, affine_shape));
            y = bias.build(ctx, y, reshape_tensor(ctx, *block.affine.bias, affine_shape));
            auto dw2 = depthwise.build(ctx, y, block.dw2);
            x = relu.build(ctx, ResidualAddModule().build(ctx, x, pointwise(ctx, dw2, block.pw2)));
        }
        if (s.project) x = pointwise(ctx, x, *s.project);
        auto sequence = ensure_backend_addressable_layout(ctx, swap_spatial.build(ctx, x));
        sequence = reshape_tensor(ctx, sequence, TensorShape::from_dims({4608, t / s.stride}));
        auto z = temporal_stage(ctx, sequence, s);
        skips[i + 1] = s.stride == 1 ? z : Interpolate1dModule({t}).build(ctx, z);
    }
    auto x = pointwise(ctx, mix(stages.size(), 512), final);
    x = reshape_tensor(ctx, x, TensorShape::from_dims({2016, t}));
    auto [mean, deviation] = frame_statistics(ctx, x, 1e-7f);
    const RepeatModule repeat({x.shape});
    auto all = concat.build(ctx, concat.build(ctx, x, repeat.build(ctx, mean)), repeat.build(ctx, deviation));
    auto context = LinearModule({6048, 128}).build(ctx, transpose.build(ctx, all), pool1);
    auto logits = LinearModule({128, 2016}).build(ctx, TanhModule().build(ctx, context), pool2);
    auto alpha = SoftmaxModule().build(ctx, transpose.build(ctx, logits));
    auto [mu, sigma] = WeightedStatisticsModule({1, 1e-7f}).build(ctx, x, alpha);
    auto stats = reshape_tensor(ctx, concat.build(ctx, mu, sigma), TensorShape::from_dims({4032}));
    return AddModule().build(ctx, MulModule().build(ctx, stats, *pool_norm.weight), *pool_norm.bias);
}
}  // namespace

std::unique_ptr<Encoder> bind_redimnet(core::BackendWeightStore & store, const assets::TensorSource & source,
                                      core::BackendType backend) {
    auto model = std::make_unique<ReDimNet>();
    model->feature_width = 400;
    model->pre = source.require_f32("pre.weight", {1, 1, 2});
    model->real = store.load_f32_tensor(source, "real.weight", {256, 1, 400});
    model->imag = store.load_f32_tensor(source, "imag.weight", {256, 1, 400});
    model->mel = store.load_f32_tensor(source, "mel.weight", {72, 256});
    model->stem = binding::conv2d_from_source(store, source, "stem", f32, 64, 1, 3, 3, true);
    model->norm = binding::norm_from_source(store, source, "norm", 64);
    for (size_t i = 0; i < model->mixes.size(); ++i) {
        for (size_t j = 0; j <= i; ++j) {
            const auto key = "s" + std::to_string(i) + ".mix" + std::to_string(j);
            model->mixes[i].push_back(store.load_f32_tensor(source, key, {4608}));
        }
    }
    struct StageConfig {
        int channels, groups, time_stride, frequency_stride, width, blocks, dim;
    };
    static constexpr StageConfig layout[] = {
        {64, 64, 1, 1, 192, 3, 72}, {64, 64, 1, 2, 256, 4, 72}, {128, 128, 2, 1, 256, 5, 96},
        {128, 128, 2, 2, 256, 5, 96}, {256, 64, 4, 1, 192, 4, 144}, {256, 256, 4, 2, 256, 3, 192}};
    static_assert(std::size(layout) == std::tuple_size_v<decltype(model->stages)>);
    for (size_t i = 0; i < model->stages.size(); ++i) {
        const auto & [channels, groups, kt, kf, width, count, dim] = layout[i];
        const auto p = "s" + std::to_string(i) + ".";
        auto & s = model->stages[i];
        s.channels = channels;
        s.groups = groups;
        s.stride = kt;
        s.dim = dim;
        s.down = binding::conv2d_from_source(store, source, p + "down", f32, width, channels / groups, kf, kt, true);
        for (int j = 0; j < count; ++j) {
            const auto b = p + "b" + std::to_string(j) + ".";
            auto & block = s.spatial.emplace_back();
            block.dw1 = binding::conv2d_from_source(store, source, b + "dw1", f32, width, 1, 3, 3, false);
            block.pw1 = binding::conv2d_from_source(store, source, b + "pw1", f32, width, width, 1, 1, true);
            block.affine = binding::norm_from_source(store, source, b + "bn", width);
            block.dw2 = binding::conv2d_from_source(store, source, b + "dw2", f32, width, 1, 3, 3, false);
            block.pw2 = binding::conv2d_from_source(store, source, b + "pw2", f32, width, width, 1, 1, true);
        }
        if (i != 3)
            s.project = binding::conv2d_from_source(store, source, p + "project", f32, channels * kf, width, 1, 1, true);
        s.reduce = binding::linear_from_source(store, source, p + "reduce", f32, dim, 4608, true);
        s.norm = binding::norm_from_source(store, source, p + "norm", dim);
        constexpr int kernels[] = {7, 19, 31, 59};
        for (size_t j = 0; j < s.temporal.size(); ++j) {
            const auto b = p + "t" + std::to_string(j) + ".";
            auto & block = s.temporal[j];
            block.depthwise = binding::depthwise_conv1d_from_source(store, source, b + "dw", f32, dim, kernels[j], true);
            block.affine = binding::norm_from_source(store, source, b + "bn", dim);
            block.projection = binding::linear_from_source(store, source, b + "pw", f32, dim, dim, true);
        }
        s.query = binding::linear_from_source(store, source, p + "q", f32, dim, dim, true);
        s.key = binding::linear_from_source(store, source, p + "k", f32, dim, dim, true);
        s.value = binding::linear_from_source(store, source, p + "v", f32, dim, dim, true);
        s.output = binding::linear_from_source(store, source, p + "out", f32, dim, dim, true);
        s.attention_norm = binding::norm_from_source(store, source, p + "attn_norm", dim);
        s.ff = binding::feed_forward_from_source(store, source,
            {p + "fc1.weight", p + "fc1.bias", p + "fc2.weight", p + "fc2.bias"}, {dim, dim}, f32, backend);
        s.ff_norm = binding::norm_from_source(store, source, p + "ff_norm", dim);
        s.expand = binding::linear_from_source(store, source, p + "expand", f32, 4608, dim, true);
    }
    model->final = binding::conv2d_from_source(store, source, "final", f32, 224, 512, 1, 1, true);
    model->pool1 = binding::linear_from_source(store, source, "pool1", f32, 128, 6048, true);
    model->pool2 = binding::linear_from_source(store, source, "pool2", f32, 2016, 128, true);
    model->pool_norm = binding::norm_from_source(store, source, "pool_norm", 4032);
    model->head = binding::linear_from_source(store, source, "head", f32, 192, 4032, true);
    return model;
}
}  // namespace engine::community_models::speaker_encoders
