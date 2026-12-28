#include "engine/framework/modules/speaker_encoders/ecapa_tdnn_runtime.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/community_models/mira_tts/speaker_encoder.h"

#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/dsp.h"
#include "engine/framework/audio/mel_spectrogram_frontend.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/conditioning_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/optimizations/fast_conv_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::community_models::mira_tts {
namespace {

namespace binding = modules::binding;

constexpr int kSampleRate = 16000;
constexpr int64_t kReferenceSamples = 96000;
constexpr int64_t kMelBins = 128;
constexpr int64_t kPerceiverDim = 128;
constexpr int64_t kPerceiverLatents = 32;
constexpr int64_t kPerceiverHeads = 8;
constexpr int64_t kPerceiverInner = 512;

namespace ecapa = modules::ecapa_tdnn;

struct PerceiverLayerWeights {
    modules::LinearWeights q;
    modules::LinearWeights kv;
    modules::LinearWeights out;
    modules::LinearWeights ff_in;
    modules::LinearWeights ff_out;
};

struct SpeakerWeights {
    std::shared_ptr<core::BackendWeightStore> store;
    std::unique_ptr<ecapa::EcapaRuntime> encoder;
    modules::LinearWeights project_context;
    core::TensorValue latents;
    std::vector<PerceiverLayerWeights> perceiver;
    core::TensorValue norm_gamma;
    modules::LinearWeights quant_project;
};

SpeakerWeights load_weights(
    const MiraTTSAssets & assets,
    core::ExecutionContext & execution,
    size_t context_bytes,
    assets::TensorStorageType linear_type,
    assets::TensorStorageType conv_type) {
    SpeakerWeights out;
    out.store = std::make_shared<core::BackendWeightStore>(
        execution.backend(), execution.backend_type(),
        "mira_tts.speaker_encoder.weights", context_bytes);
    const auto & source = *assets.speaker_encoder_weights;
    ecapa::EcapaConfig config;
    config.feature_dim = kMelBins;
    config.pooling = ecapa::Pooling::None;
    ecapa::EcapaOptions options;
    options.label = "mira_tts.ecapa";
    options.layout = ecapa::CheckpointLayout::SequentialLayers;
    options.prefix = "speaker_encoder.speaker_encoder.";
    options.conv_type = conv_type;
    options.linear_type = linear_type;
    options.weight_context_bytes = context_bytes;
    out.encoder = std::make_unique<ecapa::EcapaRuntime>(source, execution, config, options);
    out.project_context.weight = out.store->load_tensor(
        source, "perceiver.proj_context.weight", linear_type, {128, 1536});
    out.project_context.bias = out.store->load_f32_tensor(
        source, "speaker_encoder.perceiver_sampler.proj_context.bias", {128});
    out.latents = out.store->load_f32_tensor(
        source, "perceiver.latents", {1, kPerceiverLatents, kPerceiverDim});
    for (int layer = 0; layer < 2; ++layer) {
        const std::string prefix = "perceiver.layers." + std::to_string(layer);
        const std::string bias_prefix = "speaker_encoder.perceiver_sampler.layers." +
            std::to_string(layer) + ".1.";
        PerceiverLayerWeights item;
        item.q = binding::linear_from_source(*out.store, source, prefix + ".attn.q", linear_type, 512, 128, false);
        item.kv = binding::linear_from_source(*out.store, source, prefix + ".attn.kv", linear_type, 1024, 128, false);
        item.out = binding::linear_from_source(*out.store, source, prefix + ".attn.out", linear_type, 128, 512, false);
        item.ff_in.weight = out.store->load_tensor(
            source, prefix + ".ff.in.weight", linear_type, {682, 128});
        item.ff_in.bias = out.store->load_f32_tensor(source, bias_prefix + "0.bias", {682});
        item.ff_out.weight = out.store->load_tensor(
            source, prefix + ".ff.out.weight", linear_type, {128, 341});
        item.ff_out.bias = out.store->load_f32_tensor(source, bias_prefix + "2.bias", {128});
        out.perceiver.push_back(std::move(item));
    }
    out.norm_gamma = out.store->load_f32_tensor(
        source, "speaker_encoder.perceiver_sampler.norm.gamma", {128});
    out.quant_project.weight = out.store->load_tensor(
        source, "quantizer.project_in.weight", linear_type, {6, 128});
    out.quant_project.bias = out.store->load_f32_tensor(
        source, "speaker_encoder.quantizer.project_in.bias", {6});
    out.store->upload();
    return out;
}

core::TensorValue reshape_heads(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input) {
    auto x = core::ensure_backend_addressable_layout(ctx, input);
    x = core::reshape_tensor(ctx, x, core::TensorShape::from_dims(
        {input.shape.dims[0], input.shape.dims[1], kPerceiverHeads,
         kPerceiverInner / kPerceiverHeads}));
    return modules::TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, x);
}

core::TensorValue scale(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    float value) {
    return core::wrap_tensor(
        ggml_scale(ctx.ggml, input.tensor, value), input.shape, GGML_TYPE_F32);
}

core::TensorValue perceiver_attention(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & latents,
    const core::TensorValue & context,
    const PerceiverLayerWeights & weights) {
    const auto full_context = modules::ConcatModule({1}).build(ctx, latents, context);
    auto q = modules::LinearModule({128, 512, false}).build(ctx, latents, weights.q);
    auto kv = modules::LinearModule({128, 1024, false}).build(ctx, full_context, weights.kv);
    auto k = modules::SliceModule({2, 0, 512}).build(ctx, kv);
    auto v = modules::SliceModule({2, 512, 512}).build(ctx, kv);
    q = reshape_heads(ctx, q);
    k = reshape_heads(ctx, k);
    v = reshape_heads(ctx, v);
    auto scores = modules::MatMulModule{}.build(
        ctx, q, modules::TransposeModule({{0, 1, 3, 2}, 4}).build(ctx, k));
    scores = scale(ctx, scores, 1.0F / std::sqrt(64.0F));
    auto attention = core::wrap_tensor(
        ggml_soft_max(ctx.ggml,
            core::ensure_backend_addressable_layout(ctx, scores).tensor),
        scores.shape, GGML_TYPE_F32);
    auto x = modules::MatMulModule{}.build(ctx, attention, v);
    x = modules::TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, x);
    x = core::ensure_backend_addressable_layout(ctx, x);
    x = core::reshape_tensor(ctx, x, core::TensorShape::from_dims({1, 32, 512}));
    return modules::LinearModule({512, 128, false}).build(ctx, x, weights.out);
}

core::TensorValue perceiver_ff(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const PerceiverLayerWeights & weights) {
    auto x = modules::LinearModule({128, 682, true}).build(ctx, input, weights.ff_in);
    auto value = modules::SliceModule({2, 0, 341}).build(ctx, x);
    auto gate = modules::SliceModule({2, 341, 341}).build(ctx, x);
    gate = modules::GeluModule({modules::GeluApproximation::ExactErf}).build(ctx, gate);
    x = modules::MulModule{}.build(ctx, value, gate);
    return modules::LinearModule({341, 128, true}).build(ctx, x, weights.ff_out);
}

core::TensorValue rms_norm(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const core::TensorValue & gamma) {
    auto x = modules::RMSNormModule({128, 1.0e-5F, true, false})
        .build(ctx, input, {gamma, std::nullopt});
    return x;
}

core::TensorValue build_graph(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const SpeakerWeights & weights) {
    auto x = weights.encoder->build_features(ctx, input);
    x = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, x);
    x = modules::LinearModule({1536, 128, true})
        .build(ctx, x, weights.project_context);
    auto latents = modules::RepeatModule({core::TensorShape::from_dims({1, 32, 128})})
        .build(ctx, weights.latents);
    for (const auto & layer : weights.perceiver) {
        latents = modules::AddModule{}.build(
            ctx, latents, perceiver_attention(ctx, latents, x, layer));
        latents = modules::AddModule{}.build(
            ctx, latents, perceiver_ff(ctx, latents, layer));
    }
    latents = rms_norm(ctx, latents, weights.norm_gamma);
    return modules::LinearModule({128, 6, true})
        .build(ctx, latents, weights.quant_project);
}

std::vector<float> prepare_reference(const runtime::AudioBuffer & audio) {
    if (audio.sample_rate <= 0 || audio.channels <= 0 || audio.samples.empty()) {
        throw std::runtime_error("MiraTTS requires non-empty reference audio");
    }
    auto mono = engine::audio::convert_interleaved_audio_to_mono_linear_resampled(
        audio.samples, audio.sample_rate, audio.channels, kSampleRate);
    if (mono.empty()) {
        throw std::runtime_error("MiraTTS reference audio contains no samples");
    }
    // librosa.load(..., duration=8, sr=16000) in the upstream encoder limits
    // the signal before volume normalization and six-second tiling/truncation.
    mono.resize(std::min<size_t>(mono.size(), 8 * kSampleRate));
    std::vector<float> magnitudes;
    magnitudes.reserve(mono.size());
    for (float sample : mono) magnitudes.push_back(std::abs(sample));
    std::sort(magnitudes.begin(), magnitudes.end());
    if (magnitudes.back() < 0.1F) {
        const float divisor = std::max(magnitudes.back(), 1.0e-3F);
        for (float & sample : mono) sample = sample / divisor * 0.1F;
        for (float & magnitude : magnitudes) magnitude = magnitude / divisor * 0.1F;
    }
    const auto first_significant = std::upper_bound(
        magnitudes.begin(), magnitudes.end(), 0.01F);
    const size_t significant = static_cast<size_t>(magnitudes.end() - first_significant);
    if (significant > 10) {
        const size_t begin = static_cast<size_t>(0.90 * significant);
        const size_t end = static_cast<size_t>(0.99 * significant);
        float sum = 0.0F;
        for (size_t i = begin; i < end; ++i) {
            sum += *(first_significant + static_cast<std::ptrdiff_t>(i));
        }
        const float volume = sum / static_cast<float>(std::max<size_t>(1, end - begin));
        const float gain = std::clamp(0.2F / volume, 0.1F, 10.0F);
        for (float & sample : mono) sample *= gain;
    }
    float peak = 0.0F;
    for (float sample : mono) peak = std::max(peak, std::abs(sample));
    if (peak > 1.0F) {
        for (float & sample : mono) sample /= peak;
    }
    std::vector<float> fixed(static_cast<size_t>(kReferenceSamples));
    for (int64_t i = 0; i < kReferenceSamples; ++i) {
        fixed[static_cast<size_t>(i)] = mono[static_cast<size_t>(i) % mono.size()];
    }
    return fixed;
}

}  // namespace

std::vector<float> compute_mira_reference_mel(const runtime::AudioBuffer & audio, size_t threads) {
    const auto waveform = prepare_reference(audio);
    engine::audio::MelSpectrogramFrontendConfig config;
    config.sample_rate = 16000;
    config.n_fft = 1024;
    config.hop_length = 320;
    config.win_length = 640;
    config.n_mels = 128;
    config.mel_fmin = 10.0f;
    config.mel_fmax = 8000.0f;
    config.stft_center = true;
    config.waveform_padding = engine::audio::MelWaveformPadding::None;
    config.filterbank_projection = engine::audio::MelFilterbankProjection::DenseLongDouble;
    config.value_transform = engine::audio::MelValueTransform::None;
    return get_cached_mel_spectrogram_frontend(config)->extract_mono(waveform, threads).values;
}

struct MiraEcapaPerceiverEncoder::Impl {
    Impl(
        const MiraTTSAssets & assets,
        core::ExecutionContext & execution,
        size_t weight_context_bytes,
        size_t graph_context_bytes,
        assets::TensorStorageType linear_type,
        assets::TensorStorageType conv_type)
        : execution(execution),
          weights(load_weights(
              assets, execution, weight_context_bytes, linear_type, conv_type)),
          graph_context_bytes(graph_context_bytes) {}

    void ensure_graph(int64_t frames) {
        if (graph && frames == graph_frames) return;
        graph.reset();
        auto plan = std::make_unique<core::PreparedGraph>(execution,
            core::PreparedGraphConfig{"mira_tts.speaker_encoder", graph_context_bytes, 65536});
        auto & ctx = plan->build_context();
        auto input = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, kMelBins, frames}));
        input_tensor = input.tensor;
        ggml_set_input(input_tensor);
        output_tensor = build_graph(ctx, input, weights).tensor;
        ggml_set_output(output_tensor);
        ggml_build_forward_expand(plan->graph(), output_tensor);
        plan->allocate();
        graph = std::move(plan);
        graph_frames = frames;
    }

    std::vector<int32_t> encode(const runtime::AudioBuffer & audio) {
        auto mel = compute_mira_reference_mel(audio, static_cast<size_t>(
            std::max(1, execution.config().threads)));
        if (mel.size() % 128 != 0) {
            throw std::runtime_error("MiraTTS mel feature shape mismatch");
        }
        const int64_t frames = static_cast<int64_t>(mel.size() / 128);
        ensure_graph(frames);
        ggml_backend_tensor_set(
            input_tensor, mel.data(), 0, mel.size() * sizeof(float));
        graph->compute();
        std::vector<float> projected(32 * 6);
        ggml_backend_tensor_get(
            output_tensor, projected.data(), 0,
            projected.size() * sizeof(float));
        std::vector<int32_t> codes(32, 0);
        for (int row = 0; row < 32; ++row) {
            int32_t code = 0;
            int32_t radix = 1;
            for (int dim = 0; dim < 6; ++dim) {
                const float value = projected[static_cast<size_t>(row * 6 + dim)];
                const float bounded = std::tanh(value + 0.3461989760398865F) *
                    1.501500129699707F - 0.5F;
                const int32_t digit = static_cast<int32_t>(std::nearbyint(bounded)) + 2;
                code += std::clamp(digit, 0, 3) * radix;
                radix *= 4;
            }
            codes[static_cast<size_t>(row)] = code;
        }
        return codes;
    }

    core::ExecutionContext & execution;
    SpeakerWeights weights;
    size_t graph_context_bytes = 0;
    int64_t graph_frames = 0;
    std::unique_ptr<core::PreparedGraph> graph;
    ggml_tensor * input_tensor = nullptr;
    ggml_tensor * output_tensor = nullptr;
};

MiraEcapaPerceiverEncoder::MiraEcapaPerceiverEncoder(
    const MiraTTSAssets & assets,
    core::ExecutionContext & execution,
    size_t weight_context_bytes,
    size_t graph_context_bytes,
    assets::TensorStorageType linear_storage_type,
    assets::TensorStorageType conv_storage_type)
    : impl_(std::make_unique<Impl>(
          assets, execution, weight_context_bytes, graph_context_bytes,
          linear_storage_type, conv_storage_type)) {}

MiraEcapaPerceiverEncoder::~MiraEcapaPerceiverEncoder() = default;

std::vector<int32_t> MiraEcapaPerceiverEncoder::encode(
    const runtime::AudioBuffer & reference_audio) {
    return impl_->encode(reference_audio);
}

}  // namespace engine::community_models::mira_tts
