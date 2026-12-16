#include "engine/community_models/voxtream3/speaker.h"

#include "engine/framework/audio/conversion.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/attention/self_attention.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/feed_forward_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/streaming_conv_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/transformers/transformer_blocks.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <unordered_map>

namespace engine::community_models::voxtream3 {
using core::TensorValue;
using core::TensorShape;

struct SpeakerRuntime::Impl {
    core::ExecutionContext & execution;
    std::shared_ptr<const assets::TensorSource> source;
    core::BackendWeightStore store;
    std::unordered_map<std::string, TensorValue> parameters;
    std::unordered_map<std::string, modules::ChannelAffineWeights> batch_norms;
    std::unordered_map<std::string, modules::Conv1dWeights> conv1_weights;
    std::unordered_map<std::string, modules::Conv2dWeights> conv2_weights;
    std::array<modules::TransformerEncoderBlockWeights, 6> context_weights;
    modules::LinearWeights projection;
    std::unique_ptr<core::PreparedGraph> graph;
    TensorValue input, output;
    int64_t samples = 0;
    bool uploaded = false;

    Impl(core::ExecutionContext & e, std::shared_ptr<const assets::TensorSource> s)
        : execution(e), source(assets::make_prefixed_tensor_source(std::move(s), "speaker")),
          store(e.backend(), e.backend_type(), "voxtream3.speaker.weights", 8 << 20) {}

    TensorValue parameter(const std::string & name) {
        auto it = parameters.find(name);
        if (it == parameters.end()) {
            if (uploaded) throw std::runtime_error("ReDimNet graph requested a new weight after upload: " + name);
            it = parameters.emplace(name, store.load_tensor(*source, name, assets::TensorStorageType::F32,
                                                            source->require_metadata(name).shape)).first;
        }
        return it->second;
    }

    TensorValue batch_norm(core::ModuleBuildContext & ctx, TensorValue x, const std::string & prefix, float eps = 1e-5F) {
        auto it = batch_norms.find(prefix);
        const auto channels = x.shape.dims[1];
        if (it == batch_norms.end()) {
            if (uploaded) throw std::runtime_error("ReDimNet graph requested a new batch norm after upload");
            it = batch_norms.emplace(prefix,
                modules::binding::batch_norm_eval_from_source(store, *source, prefix, channels, eps)).first;
        }
        auto shape = x.shape;
        for (size_t i = 0; i < shape.rank; ++i) if (i != 1) shape.dims[i] = 1;
        auto scale = core::reshape_tensor(ctx, it->second.scale, shape);
        auto bias = core::reshape_tensor(ctx, it->second.bias, shape);
        return core::wrap_tensor(ggml_add(ctx.ggml, ggml_mul(ctx.ggml, x.tensor, scale.tensor), bias.tensor), x.shape);
    }

    TensorValue channel_norm(core::ModuleBuildContext & ctx, TensorValue x, const std::string & prefix) {
        const auto rank = x.shape.rank;
        const auto channels = x.shape.dims[1];
        auto transposed = rank == 4
            ? modules::TransposeModule({{0, 2, 3, 1}, 4}).build(ctx, x)
            : modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, x);
        transposed = modules::LayerNormModule({channels, 1e-6F, true, true})
            .build(ctx, transposed, {parameter(prefix + ".weight"), parameter(prefix + ".bias")});
        auto result = rank == 4
            ? modules::TransposeModule({{0, 3, 1, 2}, 4}).build(ctx, transposed)
            : modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, transposed);
        return core::ensure_backend_addressable_layout(ctx, result);
    }

    TensorValue conv1(core::ModuleBuildContext & ctx, TensorValue x, const std::string & prefix) {
        if (!uploaded) {
            const auto shape = source->require_metadata(prefix + ".weight").shape;
            conv1_weights.emplace(prefix, modules::binding::conv1d_from_source(store, *source, prefix,
                assets::TensorStorageType::F32, shape[0], shape[1], shape[2], source->has_tensor(prefix + ".bias")));
        }
        const auto & weights = conv1_weights.at(prefix);
        const auto & d = weights.weight.shape.dims;
        return modules::Conv1dModule({d[1], d[0], d[2], 1, 0, 1, weights.bias.has_value()}).build(ctx, x, weights);
    }

    TensorValue conv2(core::ModuleBuildContext & ctx, TensorValue x, const std::string & prefix, int pad = 0) {
        if (!uploaded) {
            const auto shape = source->require_metadata(prefix + ".weight").shape;
            conv2_weights.emplace(prefix, modules::binding::conv2d_from_source(store, *source, prefix,
                assets::TensorStorageType::F32, shape[0], shape[1], shape[2], shape[3], source->has_tensor(prefix + ".bias")));
        }
        const auto & weights = conv2_weights.at(prefix);
        const auto & d = weights.weight.shape.dims;
        return modules::Conv2dModule({d[1], d[0], d[2], d[3], 1, 1, pad, pad, 1, 1, weights.bias.has_value()})
            .build(ctx, x, weights);
    }

    TensorValue grouped_conv2(core::ModuleBuildContext & ctx, TensorValue x, const std::string & prefix,
                              int stride_f, int stride_t, int pad) {
        const bool bias = source->has_tensor(prefix + ".bias");
        const auto channels = x.shape.dims[1];
        const auto d = source->require_metadata(prefix + ".weight").shape;
        const auto multiplier = d[0] / channels;
        std::vector<float> raw;
        // A grouped convolution here has one input channel per group. Split its
        // output multiplier into ordinary depthwise convolutions, then interleave
        // channels in the original group-major order.
        ggml_tensor * stacked = nullptr;
        int64_t out_f = 0, out_t = 0;
        for (int64_t m = 0; m < multiplier; ++m) {
            const auto key = prefix + ".split." + std::to_string(m);
            auto it = parameters.find(key);
            if (it == parameters.end()) {
                if (uploaded) throw std::runtime_error("missing prepared grouped speaker weight");
                if (raw.empty()) raw = source->require_f32(prefix + ".weight");
                const size_t kernel = static_cast<size_t>(d[2] * d[3]);
                std::vector<float> selected(static_cast<size_t>(channels) * kernel);
                for (int64_t c = 0; c < channels; ++c) std::copy_n(
                    raw.begin() + static_cast<size_t>(c * multiplier + m) * kernel, kernel,
                    selected.begin() + static_cast<size_t>(c) * kernel);
                it = parameters.emplace(key, store.make_f32(TensorShape::from_dims({channels, 1, d[2], d[3]}), selected)).first;
            }
            auto y = modules::DepthwiseConv2dModule({channels, d[2], d[3], stride_f, stride_t, pad, pad, 1, 1, false})
                .build(ctx, x, {it->second, std::nullopt});
            out_f = y.shape.dims[2]; out_t = y.shape.dims[3];
            auto * packed = ggml_reshape_3d(ctx.ggml, y.tensor, out_f * out_t, 1, channels);
            stacked = stacked ? ggml_concat(ctx.ggml, stacked, packed, 1) : packed;
        }
        auto result = core::wrap_tensor(ggml_reshape_4d(ctx.ggml, stacked, out_t, out_f, d[0], 1),
                                       TensorShape::from_dims({1, d[0], out_f, out_t}));
        if (bias) {
            const auto b = core::reshape_tensor(ctx, parameter(prefix + ".bias"), TensorShape::from_dims({1, d[0], 1, 1}));
            result = core::wrap_tensor(ggml_add(ctx.ggml, result.tensor, b.tensor), result.shape);
        }
        return result;
    }

    TensorValue to1d(core::ModuleBuildContext & ctx, TensorValue x) {
        const auto d = x.shape.dims;
        x = modules::TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, x);
        return core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
                                   TensorShape::from_dims({1, d[1] * d[2], d[3]}));
    }

    TensorValue to2d(core::ModuleBuildContext & ctx, TensorValue x, int64_t channels, int64_t frequency) {
        x = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
                                TensorShape::from_dims({1, frequency, channels, x.shape.dims[2]}));
        return modules::TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, x);
    }

    TensorValue aggregate(core::ModuleBuildContext & ctx, const std::vector<TensorValue> & xs, const std::string & name) {
        const auto original = parameter(name);
        auto * softmax = ggml_soft_max(ctx.ggml, ggml_cont(ctx.ggml,
            ggml_transpose(ctx.ggml, ggml_reshape_2d(ctx.ggml, original.tensor, 1728, xs.size()))));
        auto * scales = ggml_cont(ctx.ggml, ggml_transpose(ctx.ggml, softmax));
        ggml_tensor * sum = nullptr;
        for (size_t i = 0; i < xs.size(); ++i) {
            auto * weight = ggml_view_3d(ctx.ggml, scales, 1, 1728, 1, sizeof(float),
                                         1728 * sizeof(float), i * 1728 * sizeof(float));
            auto * value = ggml_mul(ctx.ggml, xs[i].tensor, weight);
            sum = sum ? ggml_add(ctx.ggml, sum, value) : value;
        }
        return core::wrap_tensor(sum, xs.front().shape);
    }

    TensorValue time_context(core::ModuleBuildContext & ctx, TensorValue x, const std::string & prefix,
                             modules::TransformerEncoderBlockWeights & weights) {
        const auto skip = x;
        x = channel_norm(ctx, conv1(ctx, x, prefix + ".red_dim_conv.0"), prefix + ".red_dim_conv.1");
        for (int i = 0; i < 4; ++i) {
            const auto p = prefix + ".tcm." + std::to_string(i);
            const auto residual = x;
            const auto w = parameter(p + ".dwconvs.0.weight");
            const auto kernel = w.shape.dims[2];
            x = modules::DepthwiseConv1dModule({72, kernel, 1, static_cast<int>(kernel / 2), 1, true})
                .build(ctx, x, {w, parameter(p + ".dwconvs.0.bias")});
            x = batch_norm(ctx, x, p + ".norm");
            x = modules::GeluModule({modules::GeluApproximation::ExactErf}).build(ctx, x);
            x = modules::AddModule().build(ctx, residual, conv1(ctx, x, p + ".pwconv1"));
        }
        if (!uploaded) {
            namespace binding = modules::binding;
            constexpr auto storage = assets::TensorStorageType::F32;
            const auto p = prefix + ".tcm.4";
            weights.self_attention = binding::attention_from_source(store, *source,
                p + ".attention.q_proj", p + ".attention.k_proj", p + ".attention.v_proj",
                p + ".attention.out_proj", storage, 72, 72, 72, true, true);
            weights.norm1 = binding::norm_from_source(store, *source, p + ".layer_norm", 72);
            weights.feed_forward = binding::feed_forward_from_source(store, *source,
                p + ".feed_forward.intermediate_dense", p + ".feed_forward.output_dense", storage, 72, 72, true);
            weights.norm2 = binding::norm_from_source(store, *source, p + ".final_layer_norm", 72);
        }
        // ReDimNet uses post-norm for both residuals.
        const modules::LayerNormModule norm({72, 1e-6F, true, true});
        const modules::ResidualAddModule add;
        auto sequence = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, x);
        auto attended = modules::SelfAttentionModule({72, 4, true}).build(ctx, sequence, weights.self_attention);
        sequence = norm.build(ctx, add.build(ctx, sequence, attended), weights.norm1);
        auto ff = modules::FeedForwardModule({72, 72, true, modules::GeluApproximation::Tanh})
            .build(ctx, sequence, weights.feed_forward);
        sequence = norm.build(ctx, add.build(ctx, sequence, ff), weights.norm2);
        x = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, sequence);
        return modules::AddModule().build(ctx, skip, conv1(ctx, x, prefix + ".exp_dim_conv"));
    }

    void build(int64_t count) {
        samples = count;
        graph = std::make_unique<core::PreparedGraph>(execution,
            core::PreparedGraphConfig{"voxtream3.speaker", 48 << 20, 24576});
        auto & ctx = graph->build_context();
        input = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, 1, count}));
        ggml_set_input(input.tensor);
        // The spectral filters are checkpoint buffers, without .weight or .bias suffixes.
        const auto real_kernel = parameter("spec.torchfbank.2.real_kernel_pt");
        const auto imaginary_kernel = parameter("spec.torchfbank.2.image_kernel_pt");
        const auto & bins = real_kernel.shape.dims;
        const modules::Conv1dModule stft({bins[1], bins[0], bins[2], 160, 80, 1, false});
        auto real = stft.build(ctx, input, {real_kernel, std::nullopt});
        auto imaginary = stft.build(ctx, input, {imaginary_kernel, std::nullopt});
        auto * power = ggml_add(ctx.ggml, ggml_sqr(ctx.ggml, real.tensor), ggml_sqr(ctx.ggml, imaginary.tensor));
        auto spectrum = core::wrap_tensor(ggml_clamp(ctx.ggml, power, 1e-8F, 1e8F), real.shape);
        const auto mel_kernel = parameter("spec.torchfbank.2.melbanks_pt");
        const auto & filters = mel_kernel.shape.dims;
        auto mel = modules::Conv1dModule({filters[1], filters[0], filters[2], 1, 0, 1, false})
            .build(ctx, spectrum, {mel_kernel, std::nullopt});
        auto * logged = ggml_log(ctx.ggml, ggml_scale_bias(ctx.ggml,
            ggml_clamp(ctx.ggml, mel.tensor, 1e-8F, 1e8F), 1, 1e-8F));
        auto features = core::wrap_tensor(ggml_sub(ctx.ggml, logged, ggml_mean(ctx.ggml, logged)), mel.shape);
        const auto frames = features.shape.dims[2] / 4 * 4;
        features = modules::SliceModule({2, 0, frames}).build(ctx, features);
        auto x = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, features),
                                     TensorShape::from_dims({1, 1, 72, frames}));
        x = channel_norm(ctx, conv2(ctx, x, "backbone.stem.0", 1), "backbone.stem.1");
        x = to1d(ctx, x);
        x = modules::GroupNormModule({1728, 24, 1e-5F, true, true}).build(ctx, x,
            {parameter("backbone.stem_gnorm.weight"), parameter("backbone.stem_gnorm.bias")});
        std::vector<TensorValue> outputs{x};
        const int blocks[] = {2, 3, 4, 5, 4, 3}, expansion[] = {4, 3, 2, 1, 1, 1};
        const int sf[] = {1, 2, 1, 2, 1, 2}, st[] = {1, 1, 2, 1, 2, 1};
        int channels = 24, frequency = 72, time_stride = 1;
        for (int stage = 0; stage < static_cast<int>(context_weights.size()); ++stage) {
            const auto p = "backbone.stage" + std::to_string(stage);
            x = aggregate(ctx, outputs, p + ".0.w");
            x = to2d(ctx, x, channels, frequency);
            time_stride *= st[stage];
            x = grouped_conv2(ctx, x, p + ".2", sf[stage], time_stride, 0);
            channels *= sf[stage]; frequency /= sf[stage];
            for (int block = 0; block < blocks[stage]; ++block) {
                const auto b = p + "." + std::to_string(3 + block) + ".conv_block";
                const auto residual = x;
                x = grouped_conv2(ctx, x, b + ".conv1", 1, 1, 1);
                x = modules::ReluModule().build(ctx, conv2(ctx, x, b + ".conv1pw"));
                x = batch_norm(ctx, x, b + ".bn1");
                x = grouped_conv2(ctx, x, b + ".conv2", 1, 1, 1);
                x = batch_norm(ctx, conv2(ctx, x, b + ".conv2pw"), b + ".bn2");
                x = modules::ReluModule().build(ctx, modules::AddModule().build(ctx, residual, x));
            }
            int index = 3 + blocks[stage];
            if (expansion[stage] != 1) {
                x = batch_norm(ctx, conv2(ctx, x, p + "." + std::to_string(index) + ".0"),
                               p + "." + std::to_string(index) + ".1", 1e-6F);
                ++index;
            }
            x = time_context(ctx, to1d(ctx, x), p + "." + std::to_string(index + 1), context_weights[stage]);
            // nn.Upsample(mode=nearest) repeats each time value, not the sequence.
            if (time_stride > 1) {
                const auto d = x.shape.dims;
                auto * values = ggml_reshape_4d(ctx.ggml, core::ensure_backend_addressable_layout(ctx, x).tensor,
                                               1, d[2], d[1], 1);
                values = ggml_repeat_4d(ctx.ggml, values, time_stride, d[2], d[1], 1);
                x = core::wrap_tensor(ggml_reshape_3d(ctx.ggml, values, d[2] * time_stride, d[1], 1), outputs.front().shape);
            }
            x = modules::GroupNormModule({1728, 24, 1e-5F, true, true}).build(ctx, x,
                {parameter(p + "." + std::to_string(index + 3) + ".weight"),
                 parameter(p + "." + std::to_string(index + 3) + ".bias")});
            outputs.push_back(x);
        }
        x = aggregate(ctx, outputs, "backbone.fin_wght1d.w");
        x = conv2(ctx, to2d(ctx, x, channels, frequency), "backbone.head");
        // Pooling uses ordinary C*F order, unlike the backbone's frequency-major aggregation.
        const auto pooled_channels = x.shape.dims[1] * x.shape.dims[2];
        x = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
                                TensorShape::from_dims({1, pooled_channels, frames}));
        auto * mean = ggml_mean(ctx.ggml, x.tensor);
        auto * variance = ggml_scale_bias(ctx.ggml, ggml_mean(ctx.ggml,
            ggml_sqr(ctx.ggml, ggml_sub(ctx.ggml, x.tensor, mean))),
            static_cast<float>(frames) / (frames - 1), 1e-7F);
        auto * context = ggml_concat(ctx.ggml, x.tensor, ggml_repeat(ctx.ggml, mean, x.tensor), 1);
        context = ggml_concat(ctx.ggml, context, ggml_repeat(ctx.ggml, ggml_sqrt(ctx.ggml, variance), x.tensor), 1);
        auto context_value = core::wrap_tensor(context, TensorShape::from_dims({1, pooled_channels * 3, frames}));
        auto attention = conv1(ctx, context_value, "pool.linear1");
        attention = modules::TanhModule().build(ctx, attention);
        attention = conv1(ctx, attention, "pool.linear2");
        attention = modules::SoftmaxModule().build(ctx, attention);
        const auto statistics = modules::WeightedStatisticsModule({2, 1e-7F}).build(ctx, x, attention);
        auto pooled = modules::ConcatModule({1}).build(ctx, statistics.mean, statistics.stddev);
        pooled = core::reshape_tensor(ctx, pooled, TensorShape::from_dims({1, 4032}));
        pooled = batch_norm(ctx, pooled, "bn");
        if (!uploaded) {
            projection = modules::binding::linear_from_source(store, *source, "linear",
                assets::TensorStorageType::F32, 192, 4032, true);
        }
        output = modules::LinearModule({4032, 192, true}).build(ctx, pooled, projection);
        ggml_set_output(output.tensor);
        ggml_build_forward_expand(graph->graph(), output.tensor);
        if (!uploaded) { store.upload(); uploaded = true; }
        graph->allocate();
    }

    std::vector<float> encode(const runtime::AudioBuffer & reference) {
        const auto begin = std::chrono::steady_clock::now();
        auto wave = audio::convert_interleaved_audio_to_mono_torchaudio_sinc_hann_resampled(
            reference.samples, reference.sample_rate, reference.channels, 16000);
        if (wave.size() < 16000 || wave.size() > 30 * 16000) {
            throw std::runtime_error("VoXtream3 speaker reference must contain 1 to 30 seconds");
        }
        const auto count = static_cast<int64_t>(wave.size());
        if (!graph || samples != count) build(count);
        const double mean = std::accumulate(wave.begin(), wave.end(), 0.0) / count;
        double variance = 0;
        for (float v : wave) variance += (v - mean) * (v - mean);
        const double deviation = std::sqrt(variance / count) + 1e-8;
        for (auto & v : wave) v = static_cast<float>((v - mean) / deviation);
        const auto original = wave;
        wave[0] = original[0] - 0.97F * original[1];
        for (size_t i = 1; i < wave.size(); ++i) wave[i] = original[i] - 0.97F * original[i - 1];
        ggml_backend_tensor_set(input.tensor, wave.data(), 0, wave.size() * sizeof(float));
        graph->compute();
        auto embedding = core::read_tensor_f32(output.tensor);
        double norm = 0;
        for (float v : embedding) norm += static_cast<double>(v) * v;
        if (!(norm > 0)) throw std::runtime_error("VoXtream3 speaker encoder produced a zero embedding");
        norm = std::sqrt(norm);
        for (auto & v : embedding) v = static_cast<float>(v / norm);
        debug::timing_log_scalar("voxtream3.speaker.encode_ms", debug::elapsed_ms(begin));
        return embedding;
    }
};

SpeakerRuntime::SpeakerRuntime(core::ExecutionContext & execution, std::shared_ptr<const assets::TensorSource> source)
    : impl_(std::make_unique<Impl>(execution, std::move(source))) {}
SpeakerRuntime::~SpeakerRuntime() = default;
std::vector<float> SpeakerRuntime::encode(const runtime::AudioBuffer & reference) { return impl_->encode(reference); }

}  // namespace engine::community_models::voxtream3
