#include "engine/framework/codecs/vibevoice_codec_runtime.h"

#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/resampling.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/io/config.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/streaming_conv_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"
#include "engine/framework/sampling/torch_random.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::codecs {
namespace {

namespace binding = modules::binding;

constexpr int kTokenizerSampleRate = 24000;
constexpr int64_t kTokenizerKernelSize = 7;
constexpr int64_t kTokenizerLastKernelSize = 7;
constexpr int64_t kTokenizerFfnExpansion = 4;
constexpr float kTokenizerConvTransposeTrimRightRatio = 1.0F;

struct VibeVoiceTokenizerBlockWeights {
    modules::NormWeights norm;
    modules::DepthwiseConv1dWeights mixer;
    core::TensorValue gamma;
    modules::NormWeights ffn_norm;
    modules::LinearWeights ffn_linear1;
    modules::LinearWeights ffn_linear2;
    core::TensorValue ffn_gamma;
    int64_t channels = 0;
};

struct VibeVoiceTokenizerEncoderWeights {
    std::vector<modules::Conv1dWeights> downsample_layers;
    std::vector<std::vector<VibeVoiceTokenizerBlockWeights>> stages;
    std::optional<modules::NormWeights> norm;
    modules::Conv1dWeights head;
};

struct VibeVoiceTokenizerDecoderWeights {
    modules::Conv1dWeights stem;
    std::vector<modules::ConvTranspose1dWeights> upsample_layers;
    std::vector<std::vector<VibeVoiceTokenizerBlockWeights>> stages;
    std::optional<modules::NormWeights> norm;
    modules::Conv1dWeights head;
};

std::vector<float> normalize_vibevoice_prompt_waveform(
    std::vector<float> waveform,
    const VibeVoicePromptNormalization & processor) {
    double energy = 0.0;
    for (const float sample : waveform) {
        energy += static_cast<double>(sample) * static_cast<double>(sample);
    }
    const float rms = static_cast<float>(std::sqrt(energy / static_cast<double>(waveform.size())));
    const float target = std::pow(10.0F, processor.target_db_fs / 20.0F);
    const float scalar = target / (rms + processor.eps);
    float max_abs = 0.0F;
    for (float & sample : waveform) {
        sample *= scalar;
        max_abs = std::max(max_abs, std::abs(sample));
    }
    if (max_abs > 1.0F) {
        const float clip_scalar = max_abs + processor.eps;
        for (float & sample : waveform) {
            sample /= clip_scalar;
        }
    }
    return waveform;
}

std::vector<float> convert_vibevoice_audio_to_mono_resampled(
    const runtime::AudioBuffer & audio,
    int target_sample_rate_hz,
    const char * warning_context) {
    auto mono = engine::audio::mixdown_interleaved_to_mono_average(audio.samples, audio.channels);
    if (audio.sample_rate == target_sample_rate_hz || mono.empty()) {
        return mono;
    }
    engine::audio::SoxrResampleOptions options;
    options.profile = engine::audio::SoxrResampleProfile::QualityOnly;
    options.output_length_policy = engine::audio::SoxrOutputLengthPolicy::ExactExpected;
    options.output_padding = 256;
    options.reject_empty_output = true;
    options.warning_context = warning_context;
    options.fallback_description = "linear resampling";
    return engine::audio::resample_mono_soxr_or_linear(mono, audio.sample_rate, target_sample_rate_hz, options);
}

std::vector<int64_t> parse_depths(const std::string & value, const char * label) {
    if (value.empty()) {
        throw std::runtime_error(std::string("VibeVoice tokenizer missing ") + label);
    }
    std::vector<int64_t> out;
    std::stringstream stream(value);
    std::string item;
    while (std::getline(stream, item, '-')) {
        if (item.empty()) {
            throw std::runtime_error(std::string("VibeVoice tokenizer invalid ") + label);
        }
        size_t pos = 0;
        const auto depth = std::stoll(item, &pos);
        if (pos != item.size() || depth <= 0) {
            throw std::runtime_error(std::string("VibeVoice tokenizer invalid ") + label);
        }
        out.push_back(depth);
    }
    if (out.empty()) {
        throw std::runtime_error(std::string("VibeVoice tokenizer empty ") + label);
    }
    return out;
}

std::vector<int64_t> decoder_depths(const VibeVoiceTokenizerConfig & config) {
    if (!config.decoder_depths.empty()) {
        return config.decoder_depths;
    }
    auto depths = config.encoder_depths;
    std::reverse(depths.begin(), depths.end());
    return depths;
}

void validate_tokenizer_config(const VibeVoiceTokenizerConfig & config, bool require_decoder) {
    if (!config.causal) {
        throw std::runtime_error("VibeVoice tokenizer loader expects causal tokenizers");
    }
    if (config.channels <= 0 || config.vae_dim <= 0 || config.encoder_n_filters <= 0) {
        throw std::runtime_error("VibeVoice tokenizer config dimensions must be positive");
    }
    if (require_decoder && config.decoder_n_filters <= 0) {
        throw std::runtime_error("VibeVoice acoustic tokenizer decoder_n_filters must be positive");
    }
    if (config.mixer_layer != "depthwise_conv") {
        throw std::runtime_error("VibeVoice tokenizer loader expects depthwise_conv mixer");
    }
    if (config.pad_mode != "constant") {
        throw std::runtime_error("VibeVoice tokenizer loader expects constant tokenizer padding");
    }
    if (config.conv_norm != "none") {
        throw std::runtime_error("VibeVoice tokenizer loader expects conv_norm none");
    }
    if (config.layernorm != "RMSNorm") {
        throw std::runtime_error("VibeVoice tokenizer loader expects RMSNorm blocks");
    }
    if (!config.layernorm_elementwise_affine) {
        throw std::runtime_error("VibeVoice tokenizer loader expects affine RMSNorm");
    }
    if (!config.conv_bias) {
        throw std::runtime_error("VibeVoice tokenizer loader expects convolution bias");
    }
    if (!(config.layer_scale_init_value > 0.0F)) {
        throw std::runtime_error("VibeVoice tokenizer loader expects layer scale tensors");
    }
    if (config.encoder_ratios.empty()) {
        throw std::runtime_error("VibeVoice tokenizer encoder ratios must not be empty");
    }
}

VibeVoiceTokenizerBlockWeights load_block(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const std::string & prefix,
    int64_t channels,
    assets::TensorStorageType weight_storage_type) {
    if (channels <= 0) {
        throw std::runtime_error("VibeVoice tokenizer block channels must be positive");
    }
    VibeVoiceTokenizerBlockWeights weights;
    weights.channels = channels;
    weights.norm = binding::norm_weight_from_source(store, source, prefix + ".norm", channels);
    weights.mixer = binding::depthwise_conv1d_from_source(
        store, source, prefix + ".mixer.conv.conv.conv",
        weight_storage_type, channels, kTokenizerKernelSize, true);
    weights.gamma = store.load_f32_tensor(source, prefix + ".gamma", {channels});
    weights.ffn_norm = binding::norm_weight_from_source(store, source, prefix + ".ffn_norm", channels);
    weights.ffn_linear1 = binding::linear_from_source(
        store, source, prefix + ".ffn.linear1",
        weight_storage_type, kTokenizerFfnExpansion * channels, channels, true);
    weights.ffn_linear2 = binding::linear_from_source(
        store, source, prefix + ".ffn.linear2",
        weight_storage_type, channels, kTokenizerFfnExpansion * channels, true);
    weights.ffn_gamma = store.load_f32_tensor(source, prefix + ".ffn_gamma", {channels});
    return weights;
}

VibeVoiceTokenizerEncoderWeights load_encoder(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const std::string & prefix,
    const VibeVoiceTokenizerConfig & config,
    assets::TensorStorageType weight_storage_type) {
    validate_tokenizer_config(config, false);
    const auto & depths = config.encoder_depths;
    auto ratios = config.encoder_ratios;
    std::reverse(ratios.begin(), ratios.end());
    if (depths.size() != ratios.size() + 1) {
        throw std::runtime_error("VibeVoice tokenizer encoder depths/ratios mismatch");
    }

    VibeVoiceTokenizerEncoderWeights weights;
    weights.downsample_layers.reserve(depths.size());
    weights.downsample_layers.push_back(binding::conv1d_from_source(
        store, source, prefix + ".downsample_layers.0.0.conv.conv",
        weight_storage_type, config.encoder_n_filters, config.channels, kTokenizerKernelSize, true));
    for (size_t i = 0; i < ratios.size(); ++i) {
        const int64_t in_ch = config.encoder_n_filters * (int64_t{1} << static_cast<int64_t>(i));
        const int64_t out_ch = config.encoder_n_filters * (int64_t{1} << static_cast<int64_t>(i + 1));
        weights.downsample_layers.push_back(binding::conv1d_from_source(
            store, source, prefix + ".downsample_layers." + std::to_string(i + 1) + ".0.conv.conv",
            weight_storage_type, out_ch, in_ch, ratios[i] * 2, true));
    }

    weights.stages.reserve(depths.size());
    for (size_t stage = 0; stage < depths.size(); ++stage) {
        const int64_t channels = config.encoder_n_filters * (int64_t{1} << static_cast<int64_t>(stage));
        std::vector<VibeVoiceTokenizerBlockWeights> blocks;
        blocks.reserve(static_cast<size_t>(depths[stage]));
        for (int64_t block = 0; block < depths[stage]; ++block) {
            blocks.push_back(load_block(
                store,
                source,
                prefix + ".stages." + std::to_string(stage) + "." + std::to_string(block),
                channels,
                weight_storage_type));
        }
        weights.stages.push_back(std::move(blocks));
    }
    const int64_t final_channels = config.encoder_n_filters * (int64_t{1} << static_cast<int64_t>(depths.size() - 1));
    if (config.disable_last_norm) {
        weights.norm = std::nullopt;
    } else {
        weights.norm = binding::norm_weight_from_source(store, source, prefix + ".norm", final_channels);
    }
    weights.head = binding::conv1d_from_source(
        store, source, prefix + ".head.conv.conv",
        weight_storage_type, config.vae_dim, final_channels, kTokenizerLastKernelSize, true);
    return weights;
}

VibeVoiceTokenizerDecoderWeights load_decoder(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const std::string & prefix,
    const VibeVoiceTokenizerConfig & config,
    assets::TensorStorageType weight_storage_type) {
    validate_tokenizer_config(config, true);
    auto depths = decoder_depths(config);
    const auto & ratios = config.decoder_ratios;
    if (ratios.empty() || depths.size() != ratios.size() + 1) {
        throw std::runtime_error("VibeVoice tokenizer decoder depths/ratios mismatch");
    }

    VibeVoiceTokenizerDecoderWeights weights;
    const int64_t top_channels = config.decoder_n_filters * (int64_t{1} << static_cast<int64_t>(depths.size() - 1));
    weights.stem = binding::conv1d_from_source(
        store, source, prefix + ".upsample_layers.0.0.conv.conv",
        weight_storage_type, top_channels, config.vae_dim, kTokenizerKernelSize, true);
    weights.upsample_layers.reserve(ratios.size());
    for (size_t i = 0; i < ratios.size(); ++i) {
        const int64_t in_ch = config.decoder_n_filters * (int64_t{1} << static_cast<int64_t>(depths.size() - 1 - i));
        const int64_t out_ch = config.decoder_n_filters * (int64_t{1} << static_cast<int64_t>(depths.size() - 2 - i));
        weights.upsample_layers.push_back(binding::conv_transpose1d_from_source(
            store, source, prefix + ".upsample_layers." + std::to_string(i + 1) + ".0.convtr.convtr",
            weight_storage_type, in_ch, out_ch, ratios[i] * 2, true));
    }

    weights.stages.reserve(depths.size());
    for (size_t stage = 0; stage < depths.size(); ++stage) {
        const int64_t channels = config.decoder_n_filters * (int64_t{1} << static_cast<int64_t>(depths.size() - 1 - stage));
        std::vector<VibeVoiceTokenizerBlockWeights> blocks;
        blocks.reserve(static_cast<size_t>(depths[stage]));
        for (int64_t block = 0; block < depths[stage]; ++block) {
            blocks.push_back(load_block(
                store,
                source,
                prefix + ".stages." + std::to_string(stage) + "." + std::to_string(block),
                channels,
                weight_storage_type));
        }
        weights.stages.push_back(std::move(blocks));
    }
    if (config.disable_last_norm) {
        weights.norm = std::nullopt;
    } else {
        weights.norm = binding::norm_weight_from_source(store, source, prefix + ".norm", config.decoder_n_filters);
    }
    weights.head = binding::conv1d_from_source(
        store, source, prefix + ".head.conv.conv",
        weight_storage_type, config.channels, config.decoder_n_filters, kTokenizerLastKernelSize, true);
    return weights;
}

int64_t extra_padding_for_conv1d(int64_t length, int64_t kernel_size, int64_t stride, int64_t padding_total) {
    if (length <= 0 || kernel_size <= 0 || stride <= 0 || padding_total < 0) {
        throw std::runtime_error("VibeVoice tokenizer convolution padding inputs are invalid");
    }
    const double n_frames =
        (static_cast<double>(length - kernel_size + padding_total) / static_cast<double>(stride)) + 1.0;
    const int64_t ceil_frames = static_cast<int64_t>(std::ceil(n_frames));
    if (ceil_frames <= 0) {
        throw std::runtime_error("VibeVoice tokenizer convolution would produce no frames");
    }
    const int64_t ideal_length = (ceil_frames - 1) * stride + (kernel_size - padding_total);
    if (ideal_length < length) {
        throw std::runtime_error("VibeVoice tokenizer computed negative extra convolution padding");
    }
    return ideal_length - length;
}

core::TensorValue zero_like_frames(core::ModuleBuildContext & ctx, const core::TensorValue & input, int64_t frames) {
    if (frames <= 0) {
        throw std::runtime_error("VibeVoice tokenizer zero frame template requires positive frame count");
    }
    auto one = modules::SliceModule({2, 0, 1}).build(ctx, input);
    if (one.type != GGML_TYPE_F32) {
        one = core::wrap_tensor(ggml_cast(ctx.ggml, one.tensor, GGML_TYPE_F32), one.shape, GGML_TYPE_F32);
    }
    auto repeated = modules::RepeatModule({
        core::TensorShape::from_dims({input.shape.dims[0], input.shape.dims[1], frames})}).build(ctx, one);
    return core::wrap_tensor(ggml_scale(ctx.ggml, repeated.tensor, 0.0F), repeated.shape, GGML_TYPE_F32);
}

core::TensorValue constant_pad_frames(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    int64_t left,
    int64_t right) {
    if (left < 0 || right < 0) {
        throw std::runtime_error("VibeVoice tokenizer constant padding must be non-negative");
    }
    auto out = input;
    if (left > 0) {
        out = modules::ConcatModule({2}).build(ctx, zero_like_frames(ctx, input, left), out);
    }
    if (right > 0) {
        out = modules::ConcatModule({2}).build(ctx, out, zero_like_frames(ctx, input, right));
    }
    return out;
}

core::TensorValue sconv1d(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const modules::Conv1dWeights & weights,
    int64_t stride,
    int64_t dilation = 1) {
    if (weights.weight.shape.rank != 3) {
        throw std::runtime_error("VibeVoice tokenizer Conv1d weight must be rank 3");
    }
    const int64_t out_channels = weights.weight.shape.dims[0];
    const int64_t in_channels = weights.weight.shape.dims[1];
    const int64_t kernel_size = weights.weight.shape.dims[2];
    const int64_t padding_total = (kernel_size - 1) * dilation - (stride - 1);
    auto padded = constant_pad_frames(
        ctx,
        input,
        padding_total,
        extra_padding_for_conv1d(input.shape.dims[2], kernel_size, stride, padding_total));
    const modules::Conv1dModule conv({
        in_channels,
        out_channels,
        kernel_size,
        static_cast<int>(stride),
        0,
        static_cast<int>(dilation),
        weights.bias.has_value()});
    if (ctx.backend_type == core::BackendType::Vulkan && padded.shape.dims[0] > 1) {
        core::TensorValue output;
        for (int64_t batch = 0; batch < padded.shape.dims[0]; ++batch) {
            auto input_slice = modules::SliceModule({0, batch, 1}).build(ctx, padded);
            input_slice = core::ensure_backend_addressable_layout(ctx, input_slice);
            auto output_slice = conv.build(ctx, input_slice, weights);
            output = output.valid() ? modules::ConcatModule({0}).build(ctx, output, output_slice) : output_slice;
        }
        return output;
    }
    return conv.build(ctx, padded, weights);
}

core::TensorValue sconv_depthwise1d(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const modules::DepthwiseConv1dWeights & weights,
    int64_t stride,
    int64_t dilation = 1) {
    if (weights.weight.shape.rank != 3) {
        throw std::runtime_error("VibeVoice tokenizer depthwise Conv1d weight must be rank 3");
    }
    const int64_t channels = weights.weight.shape.dims[0];
    const int64_t kernel_size = weights.weight.shape.dims[2];
    const int64_t padding_total = (kernel_size - 1) * dilation - (stride - 1);
    auto padded = constant_pad_frames(
        ctx,
        input,
        padding_total,
        extra_padding_for_conv1d(input.shape.dims[2], kernel_size, stride, padding_total));
    modules::DepthwiseConv1dModule conv({
        channels,
        kernel_size,
        static_cast<int>(stride),
        0,
        static_cast<int>(dilation),
        weights.bias.has_value()});
    if (padded.shape.dims[0] == 1) {
        return conv.build(ctx, padded, weights);
    }
    core::TensorValue output;
    for (int64_t batch = 0; batch < padded.shape.dims[0]; ++batch) {
        auto input_slice = modules::SliceModule({0, batch, 1}).build(ctx, padded);
        auto output_slice = conv.build(ctx, input_slice, weights);
        output = output.valid() ? modules::ConcatModule({0}).build(ctx, output, output_slice) : output_slice;
    }
    return output;
}

core::TensorValue sconv_transpose1d(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const modules::ConvTranspose1dWeights & weights,
    int64_t stride) {
    if (weights.weight.shape.rank != 3) {
        throw std::runtime_error("VibeVoice tokenizer ConvTranspose1d weight must be rank 3");
    }
    const int64_t in_channels = weights.weight.shape.dims[0];
    const int64_t out_channels = weights.weight.shape.dims[1];
    const int64_t kernel_size = weights.weight.shape.dims[2];
    auto full = modules::ConvTranspose1dModule({
        in_channels,
        out_channels,
        kernel_size,
        static_cast<int>(stride),
        0,
        1,
        weights.bias.has_value()}).build(ctx, input, weights);
    const int64_t padding_total = kernel_size - stride;
    if (padding_total < 0) {
        throw std::runtime_error("VibeVoice tokenizer ConvTranspose1d padding_total is negative");
    }
    const int64_t padding_right = static_cast<int64_t>(std::ceil(
        static_cast<double>(padding_total) * static_cast<double>(kTokenizerConvTransposeTrimRightRatio)));
    const int64_t padding_left = padding_total - padding_right;
    const int64_t frames = full.shape.dims[2] - padding_left - padding_right;
    if (frames <= 0) {
        throw std::runtime_error("VibeVoice tokenizer ConvTranspose1d unpad removed all frames");
    }
    return modules::SliceModule({2, padding_left, frames}).build(ctx, full);
}

struct VibeVoiceStreamingBuildState {
    std::vector<ggml_tensor *> cache_inputs;
    std::vector<ggml_tensor *> cache_outputs;
    std::vector<size_t> cache_bytes;
};

core::TensorValue make_streaming_cache_input(
    core::ModuleBuildContext & ctx,
    VibeVoiceStreamingBuildState & state,
    int64_t batch,
    int64_t channels,
    int64_t frames) {
    if (batch <= 0 || channels <= 0 || frames <= 0) {
        throw std::runtime_error("VibeVoice streaming cache input requires positive dimensions");
    }
    auto * tensor = ggml_new_tensor_3d(ctx.ggml, GGML_TYPE_F32, frames, channels, batch);
    ggml_set_input(tensor);
    state.cache_inputs.push_back(tensor);
    state.cache_bytes.push_back(static_cast<size_t>(batch * channels * frames) * sizeof(float));
    return core::wrap_tensor(tensor, core::TensorShape::from_dims({batch, channels, frames}), GGML_TYPE_F32);
}

void add_streaming_cache_output(
    core::ModuleBuildContext & ctx,
    VibeVoiceStreamingBuildState & state,
    const core::TensorValue & cache) {
    auto contiguous = core::ensure_backend_addressable_layout(ctx, cache);
    ggml_set_output(contiguous.tensor);
    state.cache_outputs.push_back(contiguous.tensor);
}

core::TensorValue last_frames(core::ModuleBuildContext & ctx, const core::TensorValue & input, int64_t frames) {
    if (frames <= 0 || input.shape.dims[2] < frames) {
        throw std::runtime_error("VibeVoice streaming cache slice is outside tensor bounds");
    }
    return modules::SliceModule({2, input.shape.dims[2] - frames, frames}).build(ctx, input);
}

core::TensorValue sconv1d_streaming(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const modules::Conv1dWeights & weights,
    int64_t stride,
    VibeVoiceStreamingBuildState & state,
    bool is_final_chunk,
    int64_t dilation = 1) {
    if (weights.weight.shape.rank != 3) {
        throw std::runtime_error("VibeVoice streaming tokenizer Conv1d weight must be rank 3");
    }
    const int64_t out_channels = weights.weight.shape.dims[0];
    const int64_t in_channels = weights.weight.shape.dims[1];
    const int64_t kernel_size = weights.weight.shape.dims[2];
    const int64_t context_frames = (kernel_size - 1) * dilation - (stride - 1);
    auto cache = make_streaming_cache_input(ctx, state, input.shape.dims[0], in_channels, context_frames);
    auto full_input = modules::ConcatModule({2}).build(ctx, cache, input);
    if (is_final_chunk) {
        full_input = constant_pad_frames(
            ctx,
            full_input,
            0,
            extra_padding_for_conv1d(full_input.shape.dims[2], kernel_size, stride, context_frames));
    }
    auto output = modules::Conv1dModule({
        in_channels,
        out_channels,
        kernel_size,
        static_cast<int>(stride),
        0,
        static_cast<int>(dilation),
        weights.bias.has_value()}).build(ctx, full_input, weights);
    add_streaming_cache_output(ctx, state, last_frames(ctx, full_input, context_frames));
    return output;
}

core::TensorValue sconv_depthwise1d_streaming(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const modules::DepthwiseConv1dWeights & weights,
    int64_t stride,
    VibeVoiceStreamingBuildState & state,
    bool is_final_chunk,
    int64_t dilation = 1) {
    if (weights.weight.shape.rank != 3) {
        throw std::runtime_error("VibeVoice streaming tokenizer depthwise Conv1d weight must be rank 3");
    }
    const int64_t channels = weights.weight.shape.dims[0];
    const int64_t kernel_size = weights.weight.shape.dims[2];
    const int64_t context_frames = (kernel_size - 1) * dilation - (stride - 1);
    auto cache = make_streaming_cache_input(ctx, state, input.shape.dims[0], channels, context_frames);
    auto full_input = modules::ConcatModule({2}).build(ctx, cache, input);
    if (is_final_chunk) {
        full_input = constant_pad_frames(
            ctx,
            full_input,
            0,
            extra_padding_for_conv1d(full_input.shape.dims[2], kernel_size, stride, context_frames));
    }
    auto output = modules::DepthwiseConv1dModule({
        channels,
        kernel_size,
        static_cast<int>(stride),
        0,
        static_cast<int>(dilation),
        weights.bias.has_value()}).build(ctx, full_input, weights);
    add_streaming_cache_output(ctx, state, last_frames(ctx, full_input, context_frames));
    return output;
}

core::TensorValue sconv_transpose1d_streaming(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const modules::ConvTranspose1dWeights & weights,
    int64_t stride,
    VibeVoiceStreamingBuildState & state) {
    if (weights.weight.shape.rank != 3) {
        throw std::runtime_error("VibeVoice streaming tokenizer ConvTranspose1d weight must be rank 3");
    }
    const int64_t in_channels = weights.weight.shape.dims[0];
    const int64_t out_channels = weights.weight.shape.dims[1];
    const int64_t kernel_size = weights.weight.shape.dims[2];
    const int64_t context_frames = kernel_size - 1;
    auto cache = make_streaming_cache_input(ctx, state, input.shape.dims[0], in_channels, context_frames);
    auto full_input = modules::ConcatModule({2}).build(ctx, cache, input);
    auto full = modules::ConvTranspose1dModule({
        in_channels,
        out_channels,
        kernel_size,
        static_cast<int>(stride),
        0,
        1,
        weights.bias.has_value()}).build(ctx, full_input, weights);
    const int64_t padding_total = kernel_size - stride;
    if (padding_total < 0) {
        throw std::runtime_error("VibeVoice streaming tokenizer ConvTranspose1d padding_total is negative");
    }
    const int64_t padding_right = static_cast<int64_t>(std::ceil(
        static_cast<double>(padding_total) * static_cast<double>(kTokenizerConvTransposeTrimRightRatio)));
    const int64_t padding_left = padding_total - padding_right;
    const int64_t unpadded_frames = full.shape.dims[2] - padding_left - padding_right;
    if (unpadded_frames <= 0) {
        throw std::runtime_error("VibeVoice streaming tokenizer ConvTranspose1d unpad removed all frames");
    }
    auto unpadded = modules::SliceModule({2, padding_left, unpadded_frames}).build(ctx, full);
    const int64_t output_frames = input.shape.dims[2] * stride;
    auto output = last_frames(ctx, unpadded, output_frames);
    add_streaming_cache_output(ctx, state, last_frames(ctx, full_input, context_frames));
    return output;
}

core::TensorValue channel_rms_norm(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const modules::NormWeights & weight,
    float eps) {
    auto btc = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, input);
    btc = modules::RMSNormModule({input.shape.dims[1], eps, true, false})
              .build(ctx, btc, weight);
    return modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, btc);
}

core::TensorValue scale_channels(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const core::TensorValue & values) {
    if (values.shape.rank != 1 || values.shape.dims[0] != input.shape.dims[1]) {
        throw std::runtime_error("VibeVoice tokenizer channel scale shape mismatch");
    }
    auto scale = core::reshape_tensor(ctx, values, core::TensorShape::from_dims({1, input.shape.dims[1], 1}));
    scale = modules::RepeatModule({input.shape}).build(ctx, scale);
    return modules::MulModule{}.build(ctx, input, scale);
}

core::TensorValue linear(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const modules::LinearWeights & weights) {
    if (weights.weight.shape.rank != 2) {
        throw std::runtime_error("VibeVoice tokenizer Linear weight must be rank 2");
    }
    return modules::LinearModule({
        weights.weight.shape.dims[1],
        weights.weight.shape.dims[0],
        weights.bias.has_value(),
        GGML_PREC_DEFAULT}).build(ctx, input, weights);
}

core::TensorValue tokenizer_block(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const VibeVoiceTokenizerBlockWeights & weights,
    float eps) {
    auto residual = input;
    auto hidden = channel_rms_norm(ctx, input, weights.norm, eps);
    hidden = sconv_depthwise1d(ctx, hidden, weights.mixer, 1);
    hidden = scale_channels(ctx, hidden, weights.gamma);
    hidden = modules::AddModule{}.build(ctx, residual, hidden);

    residual = hidden;
    hidden = channel_rms_norm(ctx, hidden, weights.ffn_norm, eps);
    hidden = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, hidden);
    hidden = linear(ctx, hidden, weights.ffn_linear1);
    hidden = modules::GeluModule({modules::GeluApproximation::ExactErf}).build(ctx, hidden);
    hidden = linear(ctx, hidden, weights.ffn_linear2);
    hidden = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, hidden);
    hidden = scale_channels(ctx, hidden, weights.ffn_gamma);
    return modules::AddModule{}.build(ctx, residual, hidden);
}

core::TensorValue tokenizer_block_streaming(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const VibeVoiceTokenizerBlockWeights & weights,
    VibeVoiceStreamingBuildState & state,
    bool is_final_chunk,
    float eps) {
    auto residual = input;
    auto hidden = channel_rms_norm(ctx, input, weights.norm, eps);
    hidden = sconv_depthwise1d_streaming(ctx, hidden, weights.mixer, 1, state, is_final_chunk);
    hidden = scale_channels(ctx, hidden, weights.gamma);
    hidden = modules::AddModule{}.build(ctx, residual, hidden);

    residual = hidden;
    hidden = channel_rms_norm(ctx, hidden, weights.ffn_norm, eps);
    hidden = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, hidden);
    hidden = linear(ctx, hidden, weights.ffn_linear1);
    hidden = modules::GeluModule({modules::GeluApproximation::ExactErf}).build(ctx, hidden);
    hidden = linear(ctx, hidden, weights.ffn_linear2);
    hidden = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, hidden);
    hidden = scale_channels(ctx, hidden, weights.ffn_gamma);
    return modules::AddModule{}.build(ctx, residual, hidden);
}

core::TensorValue build_encoder(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const VibeVoiceTokenizerEncoderWeights & weights,
    const VibeVoiceTokenizerConfig & config) {
    if (weights.downsample_layers.size() != weights.stages.size()) {
        throw std::runtime_error("VibeVoice tokenizer encoder layer/stage count mismatch");
    }
    auto hidden = input;
    for (size_t stage = 0; stage < weights.stages.size(); ++stage) {
        const int64_t stride = stage == 0 ? 1 : config.encoder_ratios[config.encoder_ratios.size() - stage];
        hidden = sconv1d(ctx, hidden, weights.downsample_layers[stage], stride);
        for (const auto & block : weights.stages[stage]) {
            hidden = tokenizer_block(ctx, hidden, block, config.layernorm_eps);
        }
    }
    if (weights.norm.has_value()) {
        hidden = channel_rms_norm(ctx, hidden, *weights.norm, config.layernorm_eps);
    }
    hidden = sconv1d(ctx, hidden, weights.head, 1);
    return hidden;
}

core::TensorValue build_encoder_streaming(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const VibeVoiceTokenizerEncoderWeights & weights,
    const VibeVoiceTokenizerConfig & config,
    VibeVoiceStreamingBuildState & state,
    bool is_final_chunk) {
    if (weights.downsample_layers.size() != weights.stages.size()) {
        throw std::runtime_error("VibeVoice streaming tokenizer encoder layer/stage count mismatch");
    }
    auto hidden = input;
    for (size_t stage = 0; stage < weights.stages.size(); ++stage) {
        const int64_t stride = stage == 0 ? 1 : config.encoder_ratios[config.encoder_ratios.size() - stage];
        hidden = sconv1d_streaming(ctx, hidden, weights.downsample_layers[stage], stride, state, is_final_chunk);
        for (const auto & block : weights.stages[stage]) {
            hidden = tokenizer_block_streaming(ctx, hidden, block, state, is_final_chunk, config.layernorm_eps);
        }
    }
    if (weights.norm.has_value()) {
        hidden = channel_rms_norm(ctx, hidden, *weights.norm, config.layernorm_eps);
    }
    return sconv1d_streaming(ctx, hidden, weights.head, 1, state, is_final_chunk);
}

core::TensorValue build_decoder(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const VibeVoiceTokenizerDecoderWeights & weights,
    const VibeVoiceTokenizerConfig & config) {
    if (weights.stages.size() != weights.upsample_layers.size() + 1) {
        throw std::runtime_error("VibeVoice tokenizer decoder layer/stage count mismatch");
    }
    auto hidden = input;
    for (size_t stage = 0; stage < weights.stages.size(); ++stage) {
        if (stage == 0) {
            hidden = sconv1d(ctx, hidden, weights.stem, 1);
        } else {
            hidden = sconv_transpose1d(ctx, hidden, weights.upsample_layers[stage - 1], config.decoder_ratios[stage - 1]);
        }
        for (const auto & block : weights.stages[stage]) {
            hidden = tokenizer_block(ctx, hidden, block, config.layernorm_eps);
        }
    }
    if (weights.norm.has_value()) {
        hidden = channel_rms_norm(ctx, hidden, *weights.norm, config.layernorm_eps);
    }
    return sconv1d(ctx, hidden, weights.head, 1);
}

core::TensorValue build_decoder_streaming(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const VibeVoiceTokenizerDecoderWeights & weights,
    const VibeVoiceTokenizerConfig & config,
    VibeVoiceStreamingBuildState & state) {
    if (weights.stages.size() != weights.upsample_layers.size() + 1) {
        throw std::runtime_error("VibeVoice streaming tokenizer decoder layer/stage count mismatch");
    }
    auto hidden = input;
    for (size_t stage = 0; stage < weights.stages.size(); ++stage) {
        if (stage == 0) {
            hidden = sconv1d_streaming(ctx, hidden, weights.stem, 1, state, false);
        } else {
            hidden = sconv_transpose1d_streaming(ctx, hidden, weights.upsample_layers[stage - 1], config.decoder_ratios[stage - 1], state);
        }
        for (const auto & block : weights.stages[stage]) {
            hidden = tokenizer_block_streaming(ctx, hidden, block, state, false, config.layernorm_eps);
        }
    }
    if (weights.norm.has_value()) {
        hidden = channel_rms_norm(ctx, hidden, *weights.norm, config.layernorm_eps);
    }
    return sconv1d_streaming(ctx, hidden, weights.head, 1, state, false);
}

// GGML stores each channel contiguously. Codec callers consume one frame at a time.
VibeVoiceTokenizerLatents unpack_latents(const float * channels, int64_t frames, int64_t dim) {
    VibeVoiceTokenizerLatents result;
    result.frames = frames;
    result.dim = dim;
    result.values.resize(static_cast<size_t>(frames * dim));
    for (int64_t frame = 0; frame < frames; ++frame) {
        for (int64_t channel = 0; channel < dim; ++channel) {
            result.values[frame * dim + channel] = channels[channel * frames + frame];
        }
    }
    return result;
}

void pack_latents(const VibeVoiceTokenizerLatents & latents, float * channels) {
    for (int64_t frame = 0; frame < latents.frames; ++frame) {
        for (int64_t channel = 0; channel < latents.dim; ++channel) {
            channels[channel * latents.frames + frame] = latents.values[frame * latents.dim + channel];
        }
    }
}

std::vector<VibeVoiceTokenizerLatents> read_encoder_batch(
    ggml_tensor * output, int64_t batch_size, int64_t frames, int64_t dim) {
    const size_t stride = static_cast<size_t>(frames * dim);
    std::vector<float> channels(batch_size * stride);
    ggml_backend_tensor_get(output, channels.data(), 0, channels.size() * sizeof(float));
    std::vector<VibeVoiceTokenizerLatents> result;
    result.reserve(batch_size);
    for (int64_t batch = 0; batch < batch_size; ++batch) {
        result.push_back(unpack_latents(channels.data() + batch * stride, frames, dim));
    }
    return result;
}

class VibeVoiceTokenizerEncoderGraph {
public:
    VibeVoiceTokenizerEncoderGraph(
        const core::ExecutionContext & execution,
        const VibeVoiceTokenizerEncoderWeights & encoder,
        const VibeVoiceTokenizerConfig & config,
        const char * graph_name,
        int64_t batch_size,
        int64_t sample_capacity)
        : batch_size_(batch_size),
          sample_capacity_(sample_capacity),
          prepared_(execution, {graph_name, 32ull << 20, 65536}) {
        if (batch_size_ <= 0) {
            throw std::runtime_error("VibeVoice tokenizer encoder graph requires positive batch size");
        }
        if (sample_capacity_ <= 0) {
            throw std::runtime_error("VibeVoice tokenizer encoder graph requires positive sample capacity");
        }
        auto & build_ctx = prepared_.build_context();
        input_ = ggml_new_tensor_3d(build_ctx.ggml, GGML_TYPE_F32, sample_capacity_, 1, batch_size_);
        ggml_set_input(input_);
        auto input_value = core::wrap_tensor(
            input_,
            core::TensorShape::from_dims({batch_size_, 1, sample_capacity_}),
            GGML_TYPE_F32);

        auto output = build_encoder(
            build_ctx,
            input_value,
            encoder,
            config);
        output = core::ensure_backend_addressable_layout(build_ctx, output);
        output_ = output.tensor;
        latent_dim_ = output.shape.dims[1];
        latent_frames_ = output.shape.dims[2];
        ggml_set_output(output_);
        ggml_build_forward_expand(prepared_.graph(), output_);

        prepared_.allocate();
    }

    bool matches(int64_t batch_size, int64_t sample_capacity) const {
        return batch_size_ == batch_size && sample_capacity_ == sample_capacity;
    }

    std::vector<VibeVoiceTokenizerLatents> run(const std::vector<float> & waveforms) {
        if (static_cast<int64_t>(waveforms.size()) != batch_size_ * sample_capacity_) {
            throw std::runtime_error("VibeVoice tokenizer encoder waveform size does not match graph capacity");
        }
        ggml_backend_tensor_set(input_, waveforms.data(), 0, waveforms.size() * sizeof(float));
        prepared_.compute();

        return read_encoder_batch(output_, batch_size_, latent_frames_, latent_dim_);
    }

private:
    int64_t batch_size_ = 0;
    int64_t sample_capacity_ = 0;
    int64_t latent_dim_ = 0;
    int64_t latent_frames_ = 0;
    core::PreparedGraph prepared_;
    ggml_tensor * input_ = nullptr;
    ggml_tensor * output_ = nullptr;
};

class VibeVoiceTokenizerDecoderGraph {
public:
    VibeVoiceTokenizerDecoderGraph(
        const core::ExecutionContext & execution,
        const VibeVoiceTokenizerDecoderWeights & decoder,
        const VibeVoiceTokenizerConfig & config,
        int64_t latent_frames)
        : latent_dim_(config.vae_dim),
          latent_frames_(latent_frames),
          prepared_(execution, {"vibevoice.tokenizer.decoder", 32ull << 20, 65536}) {
        if (latent_frames_ <= 0) {
            throw std::runtime_error("VibeVoice tokenizer decoder graph requires positive latent frames");
        }
        auto & build_ctx = prepared_.build_context();
        input_ = ggml_new_tensor_3d(build_ctx.ggml, GGML_TYPE_F32, latent_frames_, latent_dim_, 1);
        ggml_set_input(input_);
        auto input_value = core::wrap_tensor(
            input_,
            core::TensorShape::from_dims({1, latent_dim_, latent_frames_}),
            GGML_TYPE_F32);

        auto output = build_decoder(build_ctx, input_value, decoder, config);
        output = core::ensure_backend_addressable_layout(build_ctx, output);
        output_ = output.tensor;
        output_samples_ = output.shape.dims[2];
        ggml_set_output(output_);
        ggml_build_forward_expand(prepared_.graph(), output_);

        prepared_.allocate();
    }

    bool matches(int64_t latent_frames) const {
        return latent_frames_ == latent_frames;
    }

    std::vector<float> run(const VibeVoiceTokenizerLatents & latents) {
        if (latents.frames != latent_frames_ || latents.dim != latent_dim_) {
            throw std::runtime_error("VibeVoice tokenizer decoder latent shape does not match graph");
        }
        if (static_cast<int64_t>(latents.values.size()) != latents.frames * latents.dim) {
            throw std::runtime_error("VibeVoice tokenizer decoder latent payload size mismatch");
        }
        std::vector<float> channel_major(static_cast<size_t>(latents.frames * latents.dim), 0.0F);
        pack_latents(latents, channel_major.data());
        ggml_backend_tensor_set(input_, channel_major.data(), 0, channel_major.size() * sizeof(float));
        prepared_.compute();
        std::vector<float> samples(static_cast<size_t>(output_samples_), 0.0F);
        ggml_backend_tensor_get(output_, samples.data(), 0, samples.size() * sizeof(float));
        return samples;
    }

private:
    int64_t latent_dim_;
    int64_t latent_frames_ = 0;
    int64_t output_samples_ = 0;
    core::PreparedGraph prepared_;
    ggml_tensor * input_ = nullptr;
    ggml_tensor * output_ = nullptr;
};

class VibeVoiceTokenizerStreamingGraph {
public:
    enum class Kind {
        AcousticEncoder,
        SemanticEncoder,
        AcousticDecoder,
    };

    VibeVoiceTokenizerStreamingGraph(
        const core::ExecutionContext & execution,
        const VibeVoiceTokenizerEncoderWeights * encoder,
        const VibeVoiceTokenizerDecoderWeights * decoder,
        const VibeVoiceTokenizerConfig & config,
        Kind kind,
        int64_t batch_size,
        int64_t input_frames,
        bool is_final_chunk)
        : latent_dim_(config.vae_dim),
          kind_(kind),
          batch_size_(batch_size),
          input_frames_(input_frames),
          is_final_chunk_(is_final_chunk),
          prepared_(execution, {graph_name(), 32ull << 20, 65536}) {
        if ((kind_ == Kind::AcousticEncoder || kind_ == Kind::SemanticEncoder) && encoder == nullptr) {
            throw std::runtime_error("VibeVoice streaming encoder graph requires encoder weights");
        }
        if (kind_ == Kind::AcousticDecoder && decoder == nullptr) {
            throw std::runtime_error("VibeVoice acoustic streaming graph requires decoder weights");
        }
        if (batch_size_ <= 0) {
            throw std::runtime_error("VibeVoice streaming tokenizer graph requires positive batch size");
        }
        if (input_frames_ <= 0) {
            throw std::runtime_error("VibeVoice streaming tokenizer graph requires positive input frames");
        }
        auto & build_ctx = prepared_.build_context();
        const int64_t input_channels = kind_ == Kind::AcousticDecoder ? latent_dim_ : 1;
        input_ = ggml_new_tensor_3d(build_ctx.ggml, GGML_TYPE_F32, input_frames_, input_channels, batch_size_);
        ggml_set_input(input_);
        auto input_value = core::wrap_tensor(
            input_,
            core::TensorShape::from_dims({batch_size_, input_channels, input_frames_}),
            GGML_TYPE_F32);

        VibeVoiceStreamingBuildState streaming_state;
        auto output = kind_ == Kind::AcousticDecoder
            ? build_decoder_streaming(build_ctx, input_value, *decoder, config, streaming_state)
            : build_encoder_streaming(build_ctx, input_value, *encoder, config, streaming_state, is_final_chunk_);
        output = core::ensure_backend_addressable_layout(build_ctx, output);
        output_ = output.tensor;
        output_channels_ = output.shape.dims[1];
        output_frames_ = output.shape.dims[2];
        ggml_set_output(output_);
        cache_inputs_ = std::move(streaming_state.cache_inputs);
        cache_outputs_ = std::move(streaming_state.cache_outputs);
        cache_bytes_ = std::move(streaming_state.cache_bytes);
        cache_sample_bytes_.reserve(cache_bytes_.size());
        for (const size_t bytes : cache_bytes_) {
            if (bytes % static_cast<size_t>(batch_size_) != 0) {
                throw std::runtime_error("VibeVoice streaming tokenizer cache batch size mismatch");
            }
            cache_sample_bytes_.push_back(bytes / static_cast<size_t>(batch_size_));
        }
        ggml_build_forward_expand(prepared_.graph(), output_);
        for (auto * cache_output : cache_outputs_) {
            ggml_build_forward_expand(prepared_.graph(), cache_output);
        }

        prepared_.allocate();
    }

    bool matches(Kind kind, int64_t batch_size, int64_t input_frames, bool is_final_chunk) const {
        return kind_ == kind && batch_size_ == batch_size && input_frames_ == input_frames &&
            is_final_chunk_ == is_final_chunk;
    }

    VibeVoiceTokenizerLatents run_encoder(
        const std::vector<float> & waveform,
        VibeVoiceTokenizerStreamingState & state) {
        if (kind_ == Kind::AcousticDecoder) {
            throw std::runtime_error("VibeVoice streaming tokenizer graph is not an encoder");
        }
        run_graph(waveform, state);
        std::vector<float> channel_major(static_cast<size_t>(output_channels_ * output_frames_), 0.0F);
        ggml_backend_tensor_get(output_, channel_major.data(), 0, channel_major.size() * sizeof(float));
        return unpack_latents(channel_major.data(), output_frames_, output_channels_);
    }

    std::vector<VibeVoiceTokenizerLatents> run_semantic_encoder_batch(
        const std::vector<std::vector<float>> & waveforms,
        const std::vector<VibeVoiceTokenizerStreamingState *> & states) {
        if (kind_ != Kind::SemanticEncoder) {
            throw std::runtime_error("VibeVoice streaming tokenizer graph is not a semantic encoder");
        }
        if (static_cast<int64_t>(waveforms.size()) != batch_size_) {
            throw std::runtime_error("VibeVoice streaming semantic encoder waveform batch size mismatch");
        }
        const size_t per_sample = static_cast<size_t>(input_frames_);
        std::vector<float> input(static_cast<size_t>(batch_size_) * per_sample, 0.0F);
        for (int64_t batch = 0; batch < batch_size_; ++batch) {
            const auto & waveform = waveforms[static_cast<size_t>(batch)];
            if (waveform.size() != per_sample) {
                throw std::runtime_error("VibeVoice streaming semantic encoder waveform size mismatch");
            }
            std::copy(
                waveform.begin(),
                waveform.end(),
                input.begin() + static_cast<std::ptrdiff_t>(batch * static_cast<int64_t>(per_sample)));
        }
        run_graph_batch(input, states);
        return read_encoder_batch(output_, batch_size_, output_frames_, output_channels_);
    }

    runtime::AudioBuffer run_acoustic_decoder(
        const VibeVoiceTokenizerLatents & latents,
        VibeVoiceTokenizerStreamingState & state) {
        if (kind_ != Kind::AcousticDecoder) {
            throw std::runtime_error("VibeVoice streaming tokenizer graph is not an acoustic decoder");
        }
        if (latents.frames != input_frames_ || latents.dim != latent_dim_) {
            throw std::runtime_error("VibeVoice streaming acoustic decoder latent shape mismatch");
        }
        if (static_cast<int64_t>(latents.values.size()) != latents.frames * latents.dim) {
            throw std::runtime_error("VibeVoice streaming acoustic decoder latent payload size mismatch");
        }
        std::vector<float> channel_major(static_cast<size_t>(latents.frames * latents.dim), 0.0F);
        pack_latents(latents, channel_major.data());
        run_graph(channel_major, state);
        std::vector<float> samples(static_cast<size_t>(output_frames_), 0.0F);
        ggml_backend_tensor_get(output_, samples.data(), 0, samples.size() * sizeof(float));
        return runtime::AudioBuffer{kTokenizerSampleRate, 1, std::move(samples)};
    }

    std::vector<runtime::AudioBuffer> run_acoustic_decoder_batch(
        const std::vector<VibeVoiceTokenizerLatents> & latents,
        const std::vector<VibeVoiceTokenizerStreamingState *> & states) {
        if (kind_ != Kind::AcousticDecoder) {
            throw std::runtime_error("VibeVoice streaming tokenizer graph is not an acoustic decoder");
        }
        if (static_cast<int64_t>(latents.size()) != batch_size_) {
            throw std::runtime_error("VibeVoice streaming acoustic decoder latent batch size mismatch");
        }
        const size_t per_sample = static_cast<size_t>(input_frames_ * latent_dim_);
        std::vector<float> input(static_cast<size_t>(batch_size_) * per_sample, 0.0F);
        for (int64_t batch = 0; batch < batch_size_; ++batch) {
            const auto & item = latents[static_cast<size_t>(batch)];
            if (item.frames != input_frames_ || item.dim != latent_dim_) {
                throw std::runtime_error("VibeVoice streaming acoustic decoder latent shape mismatch");
            }
            if (item.values.size() != per_sample) {
                throw std::runtime_error("VibeVoice streaming acoustic decoder latent payload size mismatch");
            }
            pack_latents(item, input.data() + batch * per_sample);
        }
        run_graph_batch(input, states);
        if (output_channels_ != 1) {
            throw std::runtime_error("VibeVoice streaming acoustic decoder expected mono output");
        }
        std::vector<float> samples(static_cast<size_t>(batch_size_ * output_frames_), 0.0F);
        ggml_backend_tensor_get(output_, samples.data(), 0, samples.size() * sizeof(float));
        std::vector<runtime::AudioBuffer> out(static_cast<size_t>(batch_size_));
        for (int64_t batch = 0; batch < batch_size_; ++batch) {
            auto begin = samples.begin() + static_cast<std::ptrdiff_t>(batch * output_frames_);
            auto end = begin + static_cast<std::ptrdiff_t>(output_frames_);
            out[static_cast<size_t>(batch)] = runtime::AudioBuffer{
                kTokenizerSampleRate,
                1,
                std::vector<float>(begin, end)};
        }
        return out;
    }

private:
    const char * graph_name() const noexcept {
        switch (kind_) {
        case Kind::AcousticEncoder:
            return "vibevoice.tokenizer.acoustic_streaming_encoder";
        case Kind::SemanticEncoder:
            return "vibevoice.tokenizer.semantic_streaming_encoder";
        case Kind::AcousticDecoder:
            return "vibevoice.tokenizer.acoustic_streaming_decoder";
        }
        return "vibevoice.tokenizer.streaming";
    }

    void ensure_state(VibeVoiceTokenizerStreamingState & state) const {
        if (state.caches.empty()) {
            state.caches.reserve(cache_bytes_.size());
            for (size_t bytes : cache_sample_bytes_) {
                state.caches.emplace_back(bytes / sizeof(float), 0.0F);
            }
        }
        if (state.caches.size() != cache_inputs_.size()) {
            throw std::runtime_error("VibeVoice streaming tokenizer cache count mismatch");
        }
        for (size_t i = 0; i < cache_inputs_.size(); ++i) {
            if (state.caches[i].size() * sizeof(float) != cache_sample_bytes_[i]) {
                throw std::runtime_error("VibeVoice streaming tokenizer cache shape mismatch");
            }
        }
    }

    void ensure_states(const std::vector<VibeVoiceTokenizerStreamingState *> & states) const {
        if (static_cast<int64_t>(states.size()) != batch_size_) {
            throw std::runtime_error("VibeVoice streaming tokenizer state batch size mismatch");
        }
        for (auto * state : states) {
            if (state == nullptr) {
                throw std::runtime_error("VibeVoice streaming tokenizer received null state");
            }
            ensure_state(*state);
        }
    }

    void run_graph(const std::vector<float> & input, VibeVoiceTokenizerStreamingState & state) {
        const size_t expected_input = static_cast<size_t>(
            input_frames_ * (kind_ == Kind::AcousticDecoder ? latent_dim_ : 1));
        if (input.size() != expected_input) {
            throw std::runtime_error("VibeVoice streaming tokenizer input payload size mismatch");
        }
        ensure_state(state);
        ggml_backend_tensor_set(input_, input.data(), 0, input.size() * sizeof(float));
        for (size_t i = 0; i < cache_inputs_.size(); ++i) {
            ggml_backend_tensor_set(cache_inputs_[i], state.caches[i].data(), 0, cache_sample_bytes_[i]);
        }
        prepared_.compute();
        for (size_t i = 0; i < cache_outputs_.size(); ++i) {
            ggml_backend_tensor_get(cache_outputs_[i], state.caches[i].data(), 0, cache_sample_bytes_[i]);
        }
    }

    void run_graph_batch(
        const std::vector<float> & input,
        const std::vector<VibeVoiceTokenizerStreamingState *> & states) {
        const size_t expected_input = static_cast<size_t>(
            batch_size_ * input_frames_ * (kind_ == Kind::AcousticDecoder ? latent_dim_ : 1));
        if (input.size() != expected_input) {
            throw std::runtime_error("VibeVoice streaming tokenizer batch input payload size mismatch");
        }
        ensure_states(states);
        ggml_backend_tensor_set(input_, input.data(), 0, input.size() * sizeof(float));
        for (size_t i = 0; i < cache_inputs_.size(); ++i) {
            const size_t sample_bytes = cache_sample_bytes_[i];
            const size_t sample_count = sample_bytes / sizeof(float);
            std::vector<float> cache(static_cast<size_t>(batch_size_) * sample_count, 0.0F);
            for (int64_t batch = 0; batch < batch_size_; ++batch) {
                const auto & source = states[static_cast<size_t>(batch)]->caches[i];
                std::copy(
                    source.begin(),
                    source.end(),
                    cache.begin() + static_cast<std::ptrdiff_t>(batch * static_cast<int64_t>(sample_count)));
            }
            ggml_backend_tensor_set(cache_inputs_[i], cache.data(), 0, cache.size() * sizeof(float));
        }
        prepared_.compute();
        for (size_t i = 0; i < cache_outputs_.size(); ++i) {
            const size_t sample_bytes = cache_sample_bytes_[i];
            const size_t sample_count = sample_bytes / sizeof(float);
            std::vector<float> cache(static_cast<size_t>(batch_size_) * sample_count, 0.0F);
            ggml_backend_tensor_get(cache_outputs_[i], cache.data(), 0, cache.size() * sizeof(float));
            for (int64_t batch = 0; batch < batch_size_; ++batch) {
                auto & target = states[static_cast<size_t>(batch)]->caches[i];
                std::copy(
                    cache.begin() + static_cast<std::ptrdiff_t>(batch * static_cast<int64_t>(sample_count)),
                    cache.begin() + static_cast<std::ptrdiff_t>((batch + 1) * static_cast<int64_t>(sample_count)),
                    target.begin());
            }
        }
    }

    int64_t latent_dim_;
    Kind kind_ = Kind::SemanticEncoder;
    int64_t batch_size_ = 0;
    int64_t input_frames_ = 0;
    bool is_final_chunk_ = false;
    int64_t output_channels_ = 0;
    int64_t output_frames_ = 0;
    core::PreparedGraph prepared_;
    ggml_tensor * input_ = nullptr;
    ggml_tensor * output_ = nullptr;
    std::vector<ggml_tensor *> cache_inputs_;
    std::vector<ggml_tensor *> cache_outputs_;
    std::vector<size_t> cache_bytes_;
    std::vector<size_t> cache_sample_bytes_;
};

}  // namespace

VibeVoiceTokenizerConfig parse_vibevoice_tokenizer_config(const io::json::Value & value, const char * label) {
    namespace json = io::json;
    VibeVoiceTokenizerConfig config;
    config.channels = json::optional_i64(value, "channels", config.channels);
    config.causal = json::optional_bool(value, "causal", config.causal);
    config.vae_dim = json::require_i64(value, "vae_dim");
    config.fix_std = json::optional_f32(value, "fix_std", config.fix_std);
    config.std_dist_type = json::optional_string(value, "std_dist_type", config.std_dist_type);
    config.mixer_layer = json::optional_string(value, "mixer_layer", config.mixer_layer);
    config.conv_norm = json::optional_string(value, "conv_norm", config.conv_norm);
    config.pad_mode = json::optional_string(value, "pad_mode", config.pad_mode);
    config.disable_last_norm = json::optional_bool(value, "disable_last_norm", config.disable_last_norm);
    config.layernorm = json::optional_string(value, "layernorm", config.layernorm);
    config.layernorm_eps = json::optional_f32(value, "layernorm_eps", config.layernorm_eps);
    config.layernorm_elementwise_affine =
        json::optional_bool(value, "layernorm_elementwise_affine", config.layernorm_elementwise_affine);
    config.conv_bias = json::optional_bool(value, "conv_bias", config.conv_bias);
    config.layer_scale_init_value =
        json::optional_f32(value, "layer_scale_init_value", config.layer_scale_init_value);
    config.weight_init_value = json::optional_f32(value, "weight_init_value", config.weight_init_value);
    config.encoder_n_filters = json::require_i64(value, "encoder_n_filters");
    config.encoder_ratios = json::optional_i64_array(value, "encoder_ratios");
    config.encoder_depths = parse_depths(json::optional_string(value, "encoder_depths", ""), "encoder_depths");
    config.decoder_n_filters = json::optional_i64(value, "decoder_n_filters", config.encoder_n_filters);
    config.decoder_ratios = json::optional_i64_array(value, "decoder_ratios", config.encoder_ratios);
    const auto decoder_depths = json::optional_string(value, "decoder_depths", "");
    if (!decoder_depths.empty()) config.decoder_depths = parse_depths(decoder_depths, "decoder_depths");
    engine::io::require_positive(config.channels, label);
    engine::io::require_positive(config.vae_dim, label);
    engine::io::require_positive(config.encoder_n_filters, label);
    engine::io::require_positive(config.decoder_n_filters, label);
    if (!config.causal) {
        throw std::runtime_error(std::string("VibeVoice ") + label + " must be causal");
    }
    if (config.encoder_ratios.empty()) {
        throw std::runtime_error(std::string("VibeVoice ") + label + " encoder ratios must be non-empty");
    }
    if (config.decoder_ratios.empty()) {
        config.decoder_ratios = config.encoder_ratios;
    }
    for (const auto ratio : config.encoder_ratios) {
        engine::io::require_positive(ratio, label);
    }
    for (const auto ratio : config.decoder_ratios) {
        engine::io::require_positive(ratio, label);
    }
    if (config.mixer_layer != "depthwise_conv") {
        throw std::runtime_error(std::string("VibeVoice config ") + label + " mixer_layer mismatch");
    }
    if (config.conv_norm != "none") {
        throw std::runtime_error(std::string("VibeVoice config ") + label + " conv_norm mismatch");
    }
    if (config.layernorm != "RMSNorm") {
        throw std::runtime_error(std::string("VibeVoice config ") + label + " layernorm mismatch");
    }
    return config;
}

struct VibeVoiceCodecRuntime::Impl {
    using Stream = VibeVoiceTokenizerStreamingGraph;

    core::ExecutionContext & execution;
    VibeVoiceCodecConfig config;
    core::BackendWeightStore store;
    VibeVoiceTokenizerEncoderWeights acoustic;
    VibeVoiceTokenizerDecoderWeights decoder;
    VibeVoiceTokenizerEncoderWeights semantic;

    std::unique_ptr<VibeVoiceTokenizerEncoderGraph> acoustic_encoder, semantic_encoder;
    std::unique_ptr<VibeVoiceTokenizerDecoderGraph> acoustic_decoder;
    std::unique_ptr<Stream> streaming_acoustic_encoder;
    std::unique_ptr<Stream> streaming_semantic_encoder;
    std::unique_ptr<Stream> streaming_acoustic_decoder;

    Impl(const assets::TensorSource & source, core::ExecutionContext & context,
         VibeVoiceCodecConfig cfg, const VibeVoiceCodecRuntimeOptions & options)
        : execution(context), config(std::move(cfg)),
          store(context.backend(), context.backend_type(), "vibevoice.tokenizer.weights", options.weight_context_bytes),
          acoustic(load_encoder(store, source, config.encoder_prefix, config.acoustic, options.weight_storage_type)) {
        if (config.decoder_prefix) {
            decoder = load_decoder(store, source, *config.decoder_prefix, config.acoustic, options.weight_storage_type);
        }
        if (config.semantic) {
            semantic = load_encoder(store, source, "model.semantic_tokenizer.encoder", *config.semantic, options.weight_storage_type);
        }
        store.upload();
    }

    VibeVoiceTokenizerEncoderGraph & encoder(bool use_semantic, int64_t batch, int64_t samples) {
        if (use_semantic && !config.semantic) throw std::logic_error("VibeVoice semantic encoder is disabled");
        auto & slot = use_semantic ? semantic_encoder : acoustic_encoder;
        if (!slot || !slot->matches(batch, samples)) {
            slot.reset();
            slot = std::make_unique<VibeVoiceTokenizerEncoderGraph>(
                execution, use_semantic ? semantic : acoustic, use_semantic ? config.semantic.value() : config.acoustic,
                use_semantic ? "vibevoice.tokenizer.semantic_encoder" : "vibevoice.tokenizer.acoustic_encoder",
                batch, samples);
        }
        return *slot;
    }

    Stream & stream(Stream::Kind kind, int64_t batch, int64_t frames, bool final) {
        const bool decode = kind == Stream::Kind::AcousticDecoder;
        const bool use_semantic = kind == Stream::Kind::SemanticEncoder;
        if (decode && !config.decoder_prefix) throw std::logic_error("VibeVoice acoustic decoder is disabled");
        if (use_semantic && !config.semantic) throw std::logic_error("VibeVoice semantic encoder is disabled");
        auto & slot = decode ? streaming_acoustic_decoder
                             : (use_semantic ? streaming_semantic_encoder : streaming_acoustic_encoder);
        if (!slot || !slot->matches(kind, batch, frames, final)) {
            slot.reset();
            slot = std::make_unique<Stream>(
                execution, decode ? nullptr : use_semantic ? &semantic : &acoustic, decode ? &decoder : nullptr,
                use_semantic ? config.semantic.value() : config.acoustic, kind, batch, frames, final);
        }
        return *slot;
    }

    VibeVoiceTokenizerLatents encode_stream(Stream::Kind kind, const runtime::AudioBuffer & audio,
        VibeVoiceTokenizerStreamingState & state, bool final) {
        if (audio.sample_rate <= 0 || audio.channels <= 0 || audio.samples.empty()) {
            throw std::invalid_argument("VibeVoice streaming encoder requires non-empty audio");
        }
        if (audio.channels == 1 && audio.sample_rate == kTokenizerSampleRate) {
            return stream(kind, 1, audio.samples.size(), final).run_encoder(audio.samples, state);
        }
        const auto mono = convert_vibevoice_audio_to_mono_resampled(
            audio, kTokenizerSampleRate, "VibeVoice streaming encoder");
        return stream(kind, 1, mono.size(), final).run_encoder(mono, state);
    }
};

VibeVoiceCodecRuntime::VibeVoiceCodecRuntime(const assets::TensorSource & source, core::ExecutionContext & execution,
    VibeVoiceCodecConfig config, VibeVoiceCodecRuntimeOptions options)
    : impl_(std::make_unique<Impl>(source, execution, std::move(config), options)) {}

VibeVoiceCodecRuntime::~VibeVoiceCodecRuntime() = default;

void VibeVoiceCodecRuntime::release_offline_encoder_graphs() const {
    impl_->acoustic_encoder.reset();
    impl_->semantic_encoder.reset();
}

void VibeVoiceCodecRuntime::release_runtime_graphs() const {
    release_offline_encoder_graphs();
    impl_->acoustic_decoder.reset();
    impl_->streaming_acoustic_encoder.reset();
    impl_->streaming_semantic_encoder.reset();
    impl_->streaming_acoustic_decoder.reset();
    core::trim_backend_pools(impl_->execution.backend());
}

size_t VibeVoiceCodecRuntime::cached_graph_count() const noexcept {
    return (impl_->acoustic_encoder != nullptr) + (impl_->semantic_encoder != nullptr) +
        (impl_->acoustic_decoder != nullptr) + (impl_->streaming_acoustic_encoder != nullptr) +
        (impl_->streaming_semantic_encoder != nullptr) + (impl_->streaming_acoustic_decoder != nullptr);
}

VibeVoiceAcousticLatentSample sample_vibevoice_acoustic_latents_gaussian(
    const std::vector<VibeVoiceTokenizerLatents> & means,
    float fixed_std,
    uint64_t seed,
    uint64_t start_rng_index,
    sampling::TorchRandnPrecision precision,
    const sampling::TorchCudaSamplingPolicy * cuda_policy,
    const std::vector<float> * prompt_noise_values) {
    if (means.empty()) {
        throw std::runtime_error("VibeVoice acoustic latent sampler requires non-empty means");
    }
    if (fixed_std <= 0.0F) {
        throw std::runtime_error("VibeVoice acoustic latent sampler requires positive fixed std");
    }
    const int64_t frames = means.front().frames;
    const int64_t dim = means.front().dim;
    if (frames <= 0 || dim <= 0) {
        throw std::runtime_error("VibeVoice acoustic latent sampler received invalid latent shape");
    }
    const size_t per_sample = static_cast<size_t>(frames * dim);
    for (const auto & mean : means) {
        if (mean.frames != frames || mean.dim != dim || mean.values.size() != per_sample) {
            throw std::runtime_error("VibeVoice acoustic latent sampler requires uniform batched latent shapes");
        }
    }

    const size_t batch_size = means.size();
    std::vector<float> std_noise;
    std::vector<float> latent_noise;
    uint64_t rng_index = start_rng_index;
    if (prompt_noise_values != nullptr) {
        const size_t latent_count = batch_size * per_sample;
        const size_t required_count = batch_size + latent_count;
        if (prompt_noise_values->size() < required_count) {
            throw std::runtime_error(
                "VibeVoice prompt noise file is too short: expected at least " +
                std::to_string(required_count) + " floats, got " +
                std::to_string(prompt_noise_values->size()));
        }
        std_noise.assign(
            prompt_noise_values->begin(),
            prompt_noise_values->begin() + static_cast<std::ptrdiff_t>(batch_size));
        latent_noise.assign(
            prompt_noise_values->begin() + static_cast<std::ptrdiff_t>(batch_size),
            prompt_noise_values->begin() + static_cast<std::ptrdiff_t>(required_count));
        rng_index += static_cast<uint64_t>(required_count);
    } else if (cuda_policy != nullptr) {
        uint64_t offset_blocks = (start_rng_index + 3ull) / 4ull;
        std_noise = engine::sampling::generate_torch_cuda_tensor_iterator_randn(
            batch_size,
            seed,
            offset_blocks,
            *cuda_policy,
            precision);
        offset_blocks += engine::sampling::torch_cuda_tensor_iterator_offset_blocks(
            static_cast<uint64_t>(batch_size),
            *cuda_policy);
        latent_noise = engine::sampling::generate_torch_cuda_tensor_iterator_randn(
            batch_size * per_sample,
            seed,
            offset_blocks,
            *cuda_policy,
            precision);
        offset_blocks += engine::sampling::torch_cuda_tensor_iterator_offset_blocks(
            static_cast<uint64_t>(batch_size * per_sample),
            *cuda_policy);
        rng_index = offset_blocks * 4ull;
    } else {
        std_noise = engine::sampling::generate_torch_cuda_randn(
            batch_size,
            seed,
            precision,
            start_rng_index);
        rng_index = start_rng_index + static_cast<uint64_t>(batch_size);
        latent_noise = engine::sampling::generate_torch_cuda_randn(
            batch_size * per_sample,
            seed,
            precision,
            rng_index);
        rng_index += static_cast<uint64_t>(batch_size * per_sample);
    }
    VibeVoiceAcousticLatentSample out;
    out.latents.resize(batch_size);
    out.std_values.resize(batch_size);
    out.next_rng_index = rng_index;
    const float std_scale = fixed_std / 0.8F;
    for (size_t batch = 0; batch < batch_size; ++batch) {
        out.std_values[batch] = std_noise[batch] * std_scale;
        auto & sampled = out.latents[batch];
        sampled.frames = frames;
        sampled.dim = dim;
        sampled.values.resize(per_sample);
        const auto & mean = means[batch].values;
        const size_t noise_base = batch * per_sample;
        for (size_t i = 0; i < per_sample; ++i) {
            sampled.values[i] = mean[i] + out.std_values[batch] * latent_noise[noise_base + i];
        }
    }
    return out;
}

VibeVoiceTokenizerLatents scale_vibevoice_acoustic_latents_for_connector(
    const VibeVoiceTokenizerLatents & latents,
    float speech_scaling_factor,
    float speech_bias_factor) {
    if (latents.frames <= 0 || latents.dim <= 0 ||
        static_cast<int64_t>(latents.values.size()) != latents.frames * latents.dim) {
        throw std::runtime_error("VibeVoice acoustic connector scaling received invalid latent shape");
    }
    if (speech_scaling_factor == 0.0F) {
        throw std::runtime_error("VibeVoice acoustic connector scaling factor must be non-zero");
    }
    auto out = latents;
    for (float & value : out.values) {
        value = (value + speech_bias_factor) * speech_scaling_factor;
    }
    return out;
}

VibeVoiceTokenizerLatents unscale_vibevoice_acoustic_latents_for_decoder(
    const VibeVoiceTokenizerLatents & latents,
    float speech_scaling_factor,
    float speech_bias_factor) {
    if (latents.frames <= 0 || latents.dim <= 0 ||
        static_cast<int64_t>(latents.values.size()) != latents.frames * latents.dim) {
        throw std::runtime_error("VibeVoice acoustic decoder unscaling received invalid latent shape");
    }
    if (speech_scaling_factor == 0.0F) {
        throw std::runtime_error("VibeVoice acoustic decoder unscaling factor must be non-zero");
    }
    auto out = latents;
    for (float & value : out.values) {
        value = value / speech_scaling_factor - speech_bias_factor;
    }
    return out;
}

void VibeVoiceTokenizerStreamingState::reset() {
    caches.clear();
}

void VibeVoiceTokenizerStreamingState::set_to_zero() {
    for (auto & cache : caches) {
        std::fill(cache.begin(), cache.end(), 0.0F);
    }
}

VibeVoiceTokenizerLatents VibeVoiceCodecRuntime::encode_acoustic(const runtime::AudioBuffer & audio) const {
    auto encoded = encode_acoustic_batch({audio});
    return std::move(encoded.front());
}

std::vector<VibeVoiceTokenizerLatents> VibeVoiceCodecRuntime::encode_acoustic_batch(
    const std::vector<runtime::AudioBuffer> & audio) const {
    if (audio.empty()) {
        throw std::runtime_error("VibeVoice acoustic tokenizer requires at least one audio prompt");
    }
    std::vector<std::vector<float>> waveforms;
    waveforms.reserve(audio.size());
    int64_t sample_count = 0;
    for (const auto & item : audio) {
        if (item.sample_rate <= 0 || item.channels <= 0 || item.samples.empty()) {
            throw std::runtime_error("VibeVoice acoustic tokenizer requires non-empty audio");
        }
        auto waveform = convert_vibevoice_audio_to_mono_resampled(
            item,
            kTokenizerSampleRate,
            "VibeVoice acoustic prompt");
        if (waveform.empty()) {
            throw std::runtime_error("VibeVoice acoustic tokenizer resampled audio is empty");
        }
        if (impl_->config.prompt_normalization) {
            waveform = normalize_vibevoice_prompt_waveform(std::move(waveform), *impl_->config.prompt_normalization);
        }
        sample_count = std::max(sample_count, static_cast<int64_t>(waveform.size()));
        waveforms.push_back(std::move(waveform));
    }
    const int64_t batch_size = static_cast<int64_t>(waveforms.size());
    std::vector<float> padded(static_cast<size_t>(batch_size * sample_count), 0.0F);
    for (int64_t batch = 0; batch < batch_size; ++batch) {
        const auto & waveform = waveforms[static_cast<size_t>(batch)];
        std::copy(
            waveform.begin(),
            waveform.end(),
            padded.begin() + static_cast<std::ptrdiff_t>(batch * sample_count));
    }
    return impl_->encoder(false, batch_size, sample_count).run(padded);
}

VibeVoiceTokenizerLatents VibeVoiceCodecRuntime::encode_semantic(const runtime::AudioBuffer & audio) const {
    if (audio.sample_rate <= 0 || audio.channels <= 0 || audio.samples.empty()) {
        throw std::runtime_error("VibeVoice semantic tokenizer requires non-empty audio");
    }
    const auto waveform = convert_vibevoice_audio_to_mono_resampled(
        audio,
        kTokenizerSampleRate,
        "VibeVoice semantic tokenizer");
    if (waveform.empty()) {
        throw std::runtime_error("VibeVoice semantic tokenizer resampled audio is empty");
    }
    const int64_t sample_count = static_cast<int64_t>(waveform.size());
    auto encoded = impl_->encoder(true, 1, sample_count).run(waveform);
    return std::move(encoded.front());
}

runtime::AudioBuffer VibeVoiceCodecRuntime::decode_acoustic(const VibeVoiceTokenizerLatents & latents) const {
    if (latents.frames <= 0 || latents.dim != impl_->config.acoustic.vae_dim) {
        throw std::runtime_error("VibeVoice acoustic decoder received invalid latent shape");
    }
    if (static_cast<int64_t>(latents.values.size()) != latents.frames * latents.dim) {
        throw std::runtime_error("VibeVoice acoustic decoder latent payload size mismatch");
    }
    if (!impl_->config.decoder_prefix) throw std::logic_error("VibeVoice acoustic decoder is disabled");
    auto & slot = impl_->acoustic_decoder;
    if (!slot || !slot->matches(latents.frames)) {
        slot.reset();
        slot = std::make_unique<VibeVoiceTokenizerDecoderGraph>(
            impl_->execution, impl_->decoder, impl_->config.acoustic, latents.frames);
    }
    return runtime::AudioBuffer{kTokenizerSampleRate, 1, slot->run(latents)};
}

VibeVoiceTokenizerLatents VibeVoiceCodecRuntime::encode_acoustic_streaming(
    const runtime::AudioBuffer & audio, VibeVoiceTokenizerStreamingState & state, bool final) const {
    return impl_->encode_stream(Impl::Stream::Kind::AcousticEncoder, audio, state, final);
}

VibeVoiceTokenizerLatents VibeVoiceCodecRuntime::encode_semantic_streaming(
    const runtime::AudioBuffer & audio, VibeVoiceTokenizerStreamingState & state, bool final) const {
    return impl_->encode_stream(Impl::Stream::Kind::SemanticEncoder, audio, state, final);
}

std::vector<VibeVoiceTokenizerLatents> VibeVoiceCodecRuntime::encode_semantic_streaming_batch(
    const std::vector<runtime::AudioBuffer> & audio,
    const std::vector<VibeVoiceTokenizerStreamingState *> & states) const {
    if (audio.empty()) {
        throw std::runtime_error("VibeVoice batch streaming semantic tokenizer requires non-empty audio");
    }
    if (audio.size() != states.size()) {
        throw std::runtime_error("VibeVoice batch streaming semantic tokenizer state count mismatch");
    }
    std::vector<std::vector<float>> waveforms;
    waveforms.reserve(audio.size());
    int64_t sample_count = 0;
    for (const auto & item : audio) {
        if (item.sample_rate <= 0 || item.channels <= 0 || item.samples.empty()) {
            throw std::runtime_error("VibeVoice batch streaming semantic tokenizer requires non-empty audio");
        }
        auto waveform = convert_vibevoice_audio_to_mono_resampled(
            item,
            kTokenizerSampleRate,
            "VibeVoice batch streaming semantic tokenizer");
        if (waveform.empty()) {
            throw std::runtime_error("VibeVoice batch streaming semantic tokenizer resampled audio is empty");
        }
        if (sample_count == 0) {
            sample_count = static_cast<int64_t>(waveform.size());
        } else if (static_cast<int64_t>(waveform.size()) != sample_count) {
            throw std::runtime_error("VibeVoice batch streaming semantic tokenizer requires uniform chunk size");
        }
        waveforms.push_back(std::move(waveform));
    }
    const int64_t batch_size = static_cast<int64_t>(audio.size());
    return impl_->stream(Impl::Stream::Kind::SemanticEncoder, batch_size, sample_count, false)
        .run_semantic_encoder_batch(waveforms, states);
}

runtime::AudioBuffer VibeVoiceCodecRuntime::decode_acoustic_streaming(
    const VibeVoiceTokenizerLatents & latents,
    VibeVoiceTokenizerStreamingState & state) const {
    if (latents.frames <= 0 || latents.dim != impl_->config.acoustic.vae_dim) {
        throw std::runtime_error("VibeVoice streaming acoustic decoder received invalid latent shape");
    }
    if (static_cast<int64_t>(latents.values.size()) != latents.frames * latents.dim) {
        throw std::runtime_error("VibeVoice streaming acoustic decoder latent payload size mismatch");
    }
    return impl_->stream(Impl::Stream::Kind::AcousticDecoder, 1, latents.frames, false)
        .run_acoustic_decoder(latents, state);
}

std::vector<runtime::AudioBuffer> VibeVoiceCodecRuntime::decode_acoustic_streaming_batch(
    const std::vector<VibeVoiceTokenizerLatents> & latents,
    const std::vector<VibeVoiceTokenizerStreamingState *> & states) const {
    if (latents.empty()) {
        throw std::runtime_error("VibeVoice batch streaming acoustic decoder requires non-empty latents");
    }
    if (latents.size() != states.size()) {
        throw std::runtime_error("VibeVoice batch streaming acoustic decoder state count mismatch");
    }
    const int64_t frames = latents.front().frames;
    if (frames <= 0 || latents.front().dim != impl_->config.acoustic.vae_dim) {
        throw std::runtime_error("VibeVoice batch streaming acoustic decoder received invalid latent shape");
    }
    const size_t per_sample = static_cast<size_t>(frames * latents.front().dim);
    for (const auto & item : latents) {
        if (item.frames != frames || item.dim != impl_->config.acoustic.vae_dim) {
            throw std::runtime_error("VibeVoice batch streaming acoustic decoder requires uniform latent shape");
        }
        if (item.values.size() != per_sample) {
            throw std::runtime_error("VibeVoice batch streaming acoustic decoder latent payload size mismatch");
        }
    }
    const int64_t batch_size = static_cast<int64_t>(latents.size());
    return impl_->stream(Impl::Stream::Kind::AcousticDecoder, batch_size, frames, false)
        .run_acoustic_decoder_batch(latents, states);
}

}  // namespace engine::codecs
