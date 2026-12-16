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
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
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

    TensorValue conv1(core::ModuleBuildContext & ctx, TensorValue x, const std::string & prefix,
                      int stride = 1, int padding = 0, bool kernel_buffer = false) {
        const auto w = parameter(kernel_buffer ? prefix : prefix + ".weight");
        const bool bias = !kernel_buffer && source->has_tensor(prefix + ".bias");
        return modules::Conv1dModule({w.shape.dims[1], w.shape.dims[0], w.shape.dims[2],
            stride, padding, 1, bias}).build(ctx, x, {w, bias ? std::optional<TensorValue>(parameter(prefix + ".bias")) : std::nullopt});
    }

    TensorValue conv2(core::ModuleBuildContext & ctx, TensorValue x, const std::string & prefix,
                      int stride_f = 1, int stride_t = 1, int pad = 0, bool grouped = false) {
        const auto w = parameter(prefix + ".weight");
        const bool bias = source->has_tensor(prefix + ".bias");
        const auto & d = w.shape.dims;
        if (!grouped) {
            modules::Conv2dConfig config{d[1], d[0], d[2], d[3], stride_f, stride_t, pad, pad, 1, 1, bias};
            return modules::Conv2dModule(config).build(ctx, x,
                {w, bias ? std::optional<TensorValue>(parameter(prefix + ".bias")) : std::nullopt});
        }
        const auto channels = x.shape.dims[1];
        const auto multiplier = d[0] / channels;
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
                const auto raw = source->require_f32(prefix + ".weight");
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

    TensorValue time_context(core::ModuleBuildContext & ctx, TensorValue x, const std::string & prefix) {
        const auto skip = x;
        x = channel_norm(ctx, conv1(ctx, x, prefix + ".red_dim_conv.0"), prefix + ".red_dim_conv.1");
        for (int i = 0; i < 4; ++i) {
            const auto p = prefix + ".tcm." + std::to_string(i);
            const auto residual = x;
            const auto w = parameter(p + ".dwconvs.0.weight");
            auto image = core::reshape_tensor(ctx, x, TensorShape::from_dims({1, 72, 1, x.shape.dims[2]}));
            auto kernel = core::reshape_tensor(ctx, w, TensorShape::from_dims({72, 1, 1, w.shape.dims[2]}));
            image = modules::DepthwiseConv2dModule({72, 1, w.shape.dims[2], 1, 1, 0,
                static_cast<int>(w.shape.dims[2] / 2), 1, 1, true})
                .build(ctx, image, {kernel, parameter(p + ".dwconvs.0.bias")});
            x = core::reshape_tensor(ctx, image, residual.shape);
            x = batch_norm(ctx, x, p + ".norm");
            x = modules::GeluModule({modules::GeluApproximation::ExactErf}).build(ctx, x);
            x = modules::AddModule().build(ctx, residual, conv1(ctx, x, p + ".pwconv1"));
        }
        const auto p = prefix + ".tcm.4";
        auto sequence = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, x);
        modules::AttentionWeights attention;
        attention.q_weight = parameter(p + ".attention.q_proj.weight");
        attention.q_bias = parameter(p + ".attention.q_proj.bias");
        attention.k_weight = parameter(p + ".attention.k_proj.weight");
        attention.k_bias = parameter(p + ".attention.k_proj.bias");
        attention.v_weight = parameter(p + ".attention.v_proj.weight");
        attention.v_bias = parameter(p + ".attention.v_proj.bias");
        attention.out_weight = parameter(p + ".attention.out_proj.weight");
        attention.out_bias = parameter(p + ".attention.out_proj.bias");
        auto attended = modules::SelfAttentionModule({72, 4, true}).build(ctx, sequence, attention);
        sequence = modules::AddModule().build(ctx, sequence, attended);
        sequence = modules::LayerNormModule({72, 1e-6F, true, true}).build(ctx, sequence,
            {parameter(p + ".layer_norm.weight"), parameter(p + ".layer_norm.bias")});
        modules::FeedForwardWeights feedforward{parameter(p + ".feed_forward.intermediate_dense.weight"),
            parameter(p + ".feed_forward.intermediate_dense.bias"), parameter(p + ".feed_forward.output_dense.weight"),
            parameter(p + ".feed_forward.output_dense.bias")};
        sequence = modules::AddModule().build(ctx, sequence,
            modules::FeedForwardModule({72, 72, true, modules::GeluApproximation::Tanh}).build(ctx, sequence, feedforward));
        sequence = modules::LayerNormModule({72, 1e-6F, true, true}).build(ctx, sequence,
            {parameter(p + ".final_layer_norm.weight"), parameter(p + ".final_layer_norm.bias")});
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
        auto real = conv1(ctx, input, "spec.torchfbank.2.real_kernel_pt", 160, 80, true);
        auto imaginary = conv1(ctx, input, "spec.torchfbank.2.image_kernel_pt", 160, 80, true);
        auto * power = ggml_add(ctx.ggml, ggml_sqr(ctx.ggml, real.tensor), ggml_sqr(ctx.ggml, imaginary.tensor));
        auto spectrum = core::wrap_tensor(ggml_clamp(ctx.ggml, power, 1e-8F, 1e8F), real.shape);
        auto mel = conv1(ctx, spectrum, "spec.torchfbank.2.melbanks_pt", 1, 0, true);
        auto * logged = ggml_log(ctx.ggml, ggml_scale_bias(ctx.ggml,
            ggml_clamp(ctx.ggml, mel.tensor, 1e-8F, 1e8F), 1, 1e-8F));
        auto features = core::wrap_tensor(ggml_sub(ctx.ggml, logged, ggml_mean(ctx.ggml, logged)), mel.shape);
        const auto frames = features.shape.dims[2] / 4 * 4;
        features = modules::SliceModule({2, 0, frames}).build(ctx, features);
        auto x = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, features),
                                     TensorShape::from_dims({1, 1, 72, frames}));
        x = channel_norm(ctx, conv2(ctx, x, "backbone.stem.0", 1, 1, 1), "backbone.stem.1");
        x = to1d(ctx, x);
        x = modules::GroupNormModule({1728, 24, 1e-5F, true, true}).build(ctx, x,
            {parameter("backbone.stem_gnorm.weight"), parameter("backbone.stem_gnorm.bias")});
        std::vector<TensorValue> outputs{x};
        const int blocks[] = {2, 3, 4, 5, 4, 3}, expansion[] = {4, 3, 2, 1, 1, 1};
        const int sf[] = {1, 2, 1, 2, 1, 2}, st[] = {1, 1, 2, 1, 2, 1};
        int channels = 24, frequency = 72, time_stride = 1;
        for (int stage = 0; stage < 6; ++stage) {
            const auto p = "backbone.stage" + std::to_string(stage);
            x = aggregate(ctx, outputs, p + ".0.w");
            x = to2d(ctx, x, channels, frequency);
            time_stride *= st[stage];
            x = conv2(ctx, x, p + ".2", sf[stage], time_stride, 0, true);
            channels *= sf[stage]; frequency /= sf[stage];
            for (int block = 0; block < blocks[stage]; ++block) {
                const auto b = p + "." + std::to_string(3 + block) + ".conv_block";
                const auto residual = x;
                x = conv2(ctx, x, b + ".conv1", 1, 1, 1, true);
                x = modules::ReluModule().build(ctx, conv2(ctx, x, b + ".conv1pw"));
                x = batch_norm(ctx, x, b + ".bn1");
                x = conv2(ctx, x, b + ".conv2", 1, 1, 1, true);
                x = batch_norm(ctx, conv2(ctx, x, b + ".conv2pw"), b + ".bn2");
                x = modules::ReluModule().build(ctx, modules::AddModule().build(ctx, residual, x));
            }
            int index = 3 + blocks[stage];
            if (expansion[stage] != 1) {
                x = batch_norm(ctx, conv2(ctx, x, p + "." + std::to_string(index) + ".0"),
                               p + "." + std::to_string(index) + ".1", 1e-6F);
                ++index;
            }
            x = time_context(ctx, to1d(ctx, x), p + "." + std::to_string(index + 1));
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
        attention = core::wrap_tensor(ggml_tanh(ctx.ggml, attention.tensor), attention.shape);
        attention = conv1(ctx, attention, "pool.linear2");
        attention = core::wrap_tensor(ggml_soft_max(ctx.ggml, attention.tensor), attention.shape);
        const auto statistics = modules::WeightedStatisticsModule({2, 1e-7F}).build(ctx, x, attention);
        auto pooled = modules::ConcatModule({1}).build(ctx, statistics.mean, statistics.stddev);
        pooled = core::reshape_tensor(ctx, pooled, TensorShape::from_dims({1, 4032}));
        pooled = batch_norm(ctx, pooled, "bn");
        output = modules::LinearModule({4032, 192, true}).build(ctx, pooled,
            {parameter("linear.weight"), parameter("linear.bias")});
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
