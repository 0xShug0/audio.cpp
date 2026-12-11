#include "engine/models/kokoro_tts/decoder.h"
#include "cpu_kernels.h"

#include "engine/models/kokoro_tts/assets.h"
#include "engine/models/kokoro_tts/rknn_generator.h"
#ifdef ENGINE_HAVE_NEON
#include "engine/models/kokoro_tts/neon_generator.h"
#endif

#include "engine/framework/audio/dsp.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/structural_modules.h"

#include <ggml-backend.h>
#include <ggml-alloc.h>
#include <ggml.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <stdexcept>
#include <sstream>
#include <vector>

namespace kokoro_ggml {

namespace {

namespace audio = engine::audio;
namespace core = engine::core;
namespace modules = engine::modules;

constexpr float kPi = 3.14159265358979323846f;

using engine::debug::measure_ms;

void set_graph_output(ggml_tensor * tensor) {
    ggml_set_output(tensor);
    for (ggml_tensor * backing = tensor->view_src; backing != nullptr; backing = backing->view_src) {
        ggml_set_output(backing);
    }
}

size_t tensor_offset_2d(int64_t row, int64_t col, int64_t cols) {
    return static_cast<size_t>(row * cols + col);
}

std::vector<float> make_zero_tensor_2d(int64_t rows, int64_t cols) {
    if (rows < 0 || cols < 0) {
        throw std::runtime_error("kokoro decoder tensor dimensions must be non-negative");
    }
    return std::vector<float>(static_cast<size_t>(rows * cols), 0.0f);
}

float & tensor_at(std::vector<float> & values, int64_t row, int64_t col, int64_t cols) {
    return values[tensor_offset_2d(row, col, cols)];
}

// The predictor's decoder latent as one row-major [rows][cols] block, read out of the
// predictor's graph tensor when it keeps one.
std::vector<float> read_decoder_x(const PredictorOutputs & predictor) {
    if (predictor.decoder_x_tensor == nullptr) {
        return predictor.decoder_x;
    }
    std::vector<float> values(
        static_cast<size_t>(std::max(int64_t{0}, predictor.decoder_x_rows) *
                            std::max(int64_t{0}, predictor.decoder_x_cols)),
        0.0f);
    const size_t elements = std::min(
        values.size(), static_cast<size_t>(ggml_nelements(predictor.decoder_x_tensor)));
    ggml_backend_tensor_get(
        predictor.decoder_x_tensor, values.data(), 0, elements * sizeof(float));
    return values;
}

struct TimeMaskInputs {
    ggml_tensor * keep = nullptr;
    ggml_tensor * norm = nullptr;
    int64_t frame_capacity = 0;
};

const TimeMaskInputs & add_time_mask_inputs(
    ggml_context * ctx,
    std::vector<TimeMaskInputs> & masks,
    int64_t frame_capacity) {
    if (frame_capacity <= 0) {
        throw std::runtime_error("kokoro decoder mask capacity must be positive");
    }
    TimeMaskInputs mask = {};
    mask.keep = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, frame_capacity, 1, 1);
    mask.norm = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, frame_capacity, 1, 1);
    mask.frame_capacity = frame_capacity;
    ggml_set_input(mask.keep);
    ggml_set_input(mask.norm);
    masks.push_back(mask);
    return masks.back();
}

ggml_tensor * repeat_mask_like(ggml_context * ctx, ggml_tensor * mask, ggml_tensor * like) {
    return ggml_repeat(ctx, mask, like);
}

core::TensorValue broadcast_channel_3d(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & value,
    ggml_tensor * like,
    int64_t channels) {
    core::validate_shape(value, core::TensorShape::from_dims({channels}), "kokoro decoder adain channel value");
    ggml_tensor * reshaped = ggml_reshape_3d(ctx.ggml, value.tensor, 1, channels, 1);
    return core::wrap_tensor(
        ggml_repeat(ctx.ggml, reshaped, like),
        core::TensorShape::from_dims({like->ne[2], channels, like->ne[0]}),
        GGML_TYPE_F32);
}

ggml_tensor * build_masked_adain_bct(
    core::ModuleBuildContext & build_ctx,
    ggml_tensor * x,
    const core::TensorValue & gamma,
    const core::TensorValue & beta,
    int64_t channels,
    float eps,
    std::vector<TimeMaskInputs> & masks) {
    const TimeMaskInputs & mask = add_time_mask_inputs(build_ctx.ggml, masks, x->ne[0]);
    ggml_tensor * keep = repeat_mask_like(build_ctx.ggml, mask.keep, x);
    ggml_tensor * norm = repeat_mask_like(build_ctx.ggml, mask.norm, x);
    ggml_tensor * masked = ggml_mul(build_ctx.ggml, x, norm);
    ggml_tensor * mean = ggml_mean(build_ctx.ggml, masked);
    ggml_tensor * centered = ggml_sub(build_ctx.ggml, x, ggml_repeat(build_ctx.ggml, mean, x));
    ggml_tensor * centered_for_variance = ggml_mul(build_ctx.ggml, centered, norm);
    ggml_tensor * squared = ggml_mul(build_ctx.ggml, centered, centered_for_variance);
    ggml_tensor * variance = ggml_mean(build_ctx.ggml, squared);
    ggml_tensor * stddev = ggml_sqrt(build_ctx.ggml, ggml_scale_bias(build_ctx.ggml, variance, 1.0f, eps));
    ggml_tensor * normalized = ggml_div(build_ctx.ggml, centered, ggml_repeat(build_ctx.ggml, stddev, x));
    normalized = ggml_mul(build_ctx.ggml, normalized, keep);
    const auto gamma_rep = broadcast_channel_3d(build_ctx, gamma, x, channels);
    const auto beta_rep = broadcast_channel_3d(build_ctx, beta, x, channels);
    ggml_tensor * out = ggml_add(
        build_ctx.ggml,
        ggml_mul(build_ctx.ggml, normalized, gamma_rep.tensor),
        beta_rep.tensor);
    return ggml_mul(build_ctx.ggml, out, keep);
}

ggml_tensor * build_adain_bct(
    core::ModuleBuildContext & build_ctx,
    ggml_tensor * x,
    const core::TensorValue & gamma,
    const core::TensorValue & beta,
    int64_t channels,
    float eps) {
    ggml_tensor * x_for_stats = ggml_cont(build_ctx.ggml, x);
    ggml_tensor * mean = ggml_mean(build_ctx.ggml, x_for_stats);
    ggml_tensor * centered = ggml_sub(build_ctx.ggml, x, ggml_repeat(build_ctx.ggml, mean, x));
    ggml_tensor * squared = ggml_mul(build_ctx.ggml, centered, centered);
    ggml_tensor * variance = ggml_mean(build_ctx.ggml, ggml_cont(build_ctx.ggml, squared));
    ggml_tensor * stddev = ggml_sqrt(build_ctx.ggml, ggml_scale_bias(build_ctx.ggml, variance, 1.0f, eps));
    ggml_tensor * normalized = ggml_div(build_ctx.ggml, centered, ggml_repeat(build_ctx.ggml, stddev, x));
    const auto gamma_rep = broadcast_channel_3d(build_ctx, gamma, x, channels);
    const auto beta_rep = broadcast_channel_3d(build_ctx, beta, x, channels);
    return ggml_add(
        build_ctx.ggml,
        ggml_mul(build_ctx.ggml, normalized, gamma_rep.tensor),
        beta_rep.tensor);
}

void upload_time_masks(
    const std::vector<TimeMaskInputs> & masks,
    int64_t valid_base_frames,
    int64_t base_frame_capacity) {
    if (valid_base_frames <= 0 || valid_base_frames > base_frame_capacity) {
        throw std::runtime_error("kokoro decoder valid frame count exceeds prepared capacity");
    }
    for (const TimeMaskInputs & mask : masks) {
        if (mask.frame_capacity <= 0 || mask.frame_capacity < base_frame_capacity) {
            std::ostringstream message;
            message << "kokoro decoder mask capacity is not aligned with graph capacity"
                    << " mask_frames=" << mask.frame_capacity
                    << " valid_base_frames=" << valid_base_frames
                    << " base_frame_capacity=" << base_frame_capacity;
            throw std::runtime_error(message.str());
        }
        const int64_t scale = mask.frame_capacity / base_frame_capacity;
        const int64_t offset = mask.frame_capacity % base_frame_capacity;
        if (scale <= 0 || offset > 1) {
            std::ostringstream message;
            message << "kokoro decoder mask capacity is not represented by the generator length schedule"
                    << " mask_frames=" << mask.frame_capacity
                    << " base_frame_capacity=" << base_frame_capacity
                    << " scale=" << scale
                    << " offset=" << offset;
            throw std::runtime_error(message.str());
        }
        const int64_t valid_frames = valid_base_frames * scale + offset;
        if (valid_frames <= 0 || valid_frames > mask.frame_capacity) {
            throw std::runtime_error("kokoro decoder mask valid frame count is invalid");
        }
        std::vector<float> keep(static_cast<size_t>(mask.frame_capacity), 0.0f);
        std::vector<float> norm(static_cast<size_t>(mask.frame_capacity), 0.0f);
        std::fill(keep.begin(), keep.begin() + valid_frames, 1.0f);
        const float norm_value = static_cast<float>(mask.frame_capacity) / static_cast<float>(valid_frames);
        std::fill(norm.begin(), norm.begin() + valid_frames, norm_value);
        ggml_backend_tensor_set(mask.keep, keep.data(), 0, ggml_nbytes(mask.keep));
        if (mask.norm != nullptr) {
            ggml_backend_tensor_set(mask.norm, norm.data(), 0, ggml_nbytes(mask.norm));
        }
    }
}

ggml_tensor * reflect_pad_left_1_bct_decoder(ggml_context * ctx, ggml_tensor * x) {
    core::ModuleBuildContext build_ctx = {};
    build_ctx.ggml = ctx;
    const auto input = core::wrap_tensor(
        x,
        core::TensorShape::from_dims({x->ne[2], x->ne[1], x->ne[0]}),
        GGML_TYPE_F32);
    const auto output = modules::ReflectPad1dModule({1, 0}).build(build_ctx, input);
    return output.tensor;
}


ggml_tensor * build_snake1d_bct_decoder(
    ggml_context * ctx,
    ggml_tensor * x,
    const core::TensorValue & alpha,
    bool use_cpu_fastpath) {
    if (use_cpu_fastpath && x->type == GGML_TYPE_F32 &&
        alpha.type == GGML_TYPE_F32 && ggml_is_contiguous(x) && ggml_is_contiguous(alpha.tensor)) {
        return ggml_map_custom2(ctx, x, alpha.tensor, cpu_detail::kokoro_snake_cpu, GGML_N_TASKS_MAX, nullptr);
    }
    core::ModuleBuildContext build_ctx = {};
    build_ctx.ggml = ctx;
    const int64_t batch = x->ne[2];
    const int64_t channels = x->ne[1];
    const int64_t frames = x->ne[0];
    const auto input = core::wrap_tensor(x, core::TensorShape::from_dims({batch, channels, frames}), GGML_TYPE_F32);
    modules::Snake1dWeights weights = {};
    weights.alpha = core::wrap_tensor(
        ggml_reshape_1d(ctx, alpha.tensor, channels),
        core::TensorShape::from_dims({channels}),
        alpha.type);
    const auto output = modules::Snake1dModule({channels}).build(build_ctx, input, weights);
    return output.tensor;
}

ggml_tensor * build_adaptive_instance_norm_bct_decoder(
    ggml_context * ctx,
    ggml_tensor * x,
    const KokoroWeights::AdaIn1dWeights & weights,
    const core::TensorValue & style,
    std::vector<TimeMaskInputs> & masks,
    bool use_time_masks,
    bool use_cpu_fastpath) {
    const int64_t batch = x->ne[2];
    const int64_t channels = x->ne[1];
    const int64_t frames = x->ne[0];
    core::ModuleBuildContext build_ctx = {};
    build_ctx.ggml = ctx;
    const auto affine = modules::LinearModule({
        weights.fc.in_features,
        weights.fc.out_features,
        weights.fc.use_bias}).build(
            build_ctx,
            style,
            {
                weights.fc.weight,
                weights.fc.bias,
            });
    ggml_tensor * affine_contiguous = ggml_cont(ctx, affine.tensor);
    const auto scale_delta = core::wrap_tensor(
        ggml_view_2d(ctx, affine_contiguous, channels, 1, affine_contiguous->nb[1], 0),
        core::TensorShape::from_dims({1, channels}),
        GGML_TYPE_F32);
    const auto shift = core::wrap_tensor(
        ggml_view_2d(
            ctx,
            affine_contiguous,
            channels,
            1,
            affine_contiguous->nb[1],
            static_cast<size_t>(channels) * affine_contiguous->nb[0]),
        core::TensorShape::from_dims({1, channels}),
        GGML_TYPE_F32);
    const auto gamma_2d = core::wrap_tensor(
        ggml_scale_bias(ctx, scale_delta.tensor, 1.0f, 1.0f),
        scale_delta.shape,
        GGML_TYPE_F32);
    const auto gamma = core::wrap_tensor(
        ggml_reshape_1d(ctx, gamma_2d.tensor, channels),
        core::TensorShape::from_dims({channels}),
        GGML_TYPE_F32);
    const auto beta = core::wrap_tensor(
        ggml_reshape_1d(ctx, shift.tensor, channels),
        core::TensorShape::from_dims({channels}),
        GGML_TYPE_F32);
    (void)batch;
    (void)frames;
    if (use_cpu_fastpath && !use_time_masks && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x)) {
        return ggml_map_custom3(ctx, x, gamma.tensor, beta.tensor,
            cpu_detail::kokoro_adain_cpu, GGML_N_TASKS_MAX, const_cast<float *>(&weights.eps));
    }
    if (use_time_masks) {
        return build_masked_adain_bct(build_ctx, x, gamma, beta, channels, weights.eps, masks);
    }
    return build_adain_bct(build_ctx, x, gamma, beta, channels, weights.eps);
}

template <typename ConvWeightsT>
modules::Conv1dWeights make_conv1d_weights(core::ModuleBuildContext & ctx, const ConvWeightsT & conv) {
    (void)ctx;
    modules::Conv1dWeights weights = {};
    weights.weight = conv.weight;
    if (conv.use_bias) {
        weights.bias = conv.bias;
    }
    return weights;
}

modules::ConvTranspose1dWeights make_conv_transpose1d_weights(
    core::ModuleBuildContext & ctx,
    const KokoroWeights::WeightNormConvTranspose1dWeights & conv) {
    (void)ctx;
    modules::ConvTranspose1dWeights weights = {};
    weights.weight = conv.weight;
    if (conv.use_bias) {
        weights.bias = conv.bias;
    }
    return weights;
}


template <typename ConvWeightsT>
ggml_tensor * build_decoder_conv1d_bct(
    ggml_context * ctx,
    ggml_tensor * input,
    const ConvWeightsT & conv,
    bool allow_cpu_fastpath) {
    if (conv.groups != 1) {
        throw std::runtime_error("kokoro decoder conv1d requires groups == 1");
    }
    if (allow_cpu_fastpath &&
        conv.kernel == 1 &&
        conv.stride == 1 &&
        conv.padding == 0 &&
        conv.dilation == 1) {
        ggml_tensor * x = ggml_is_contiguous(input) ? input : ggml_cont(ctx, input);
        ggml_tensor * x_2d = ggml_reshape_2d(ctx, x, input->ne[0], input->ne[1]);
        ggml_tensor * x_t = ggml_cont(ctx, ggml_transpose(ctx, x_2d));
        ggml_tensor * w = ggml_reshape_2d(ctx, conv.weight.tensor, conv.in_channels, conv.out_channels);
        ggml_tensor * y_t = ggml_mul_mat(ctx, w, x_t);
        ggml_tensor * y_2d = ggml_cont(ctx, ggml_transpose(ctx, y_t));
        if (conv.use_bias) {
            ggml_tensor * b = ggml_reshape_2d(ctx, conv.bias->tensor, 1, conv.out_channels);
            y_2d = ggml_add(ctx, y_2d, b);
        }
        return ggml_reshape_3d(ctx, y_2d, y_2d->ne[0], y_2d->ne[1], 1);
    }
    // Keep the existing device/non-F32 paths. Weight objects outlive this graph.
    if (allow_cpu_fastpath && input->ne[2] == 1 &&
        input->type == GGML_TYPE_F32 && conv.weight.tensor->type == GGML_TYPE_F32) {
        const int64_t frames = (input->ne[0] + 2 * conv.padding -
            conv.dilation * (conv.kernel - 1) - 1) / conv.stride + 1;
        // im2col understands channel strides; only the time axis must be packed.
        ggml_tensor * args[] = {input->nb[0] == sizeof(float) ? input : ggml_cont(ctx, input)};
        ggml_tensor * columns = ggml_custom_4d(ctx, GGML_TYPE_F32,
            conv.in_channels * conv.kernel, frames, 1, 1, args, 1,
            cpu_detail::kokoro_im2col_rows<ConvWeightsT>, GGML_N_TASKS_MAX, const_cast<ConvWeightsT *>(&conv));
        ggml_tensor * weights = ggml_reshape_2d(ctx, conv.weight.tensor,
            conv.in_channels * conv.kernel, conv.out_channels);
        ggml_tensor * y = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, columns, weights),
            frames, conv.out_channels, 1);
        if (conv.use_bias) {
            y = ggml_add(ctx, y, ggml_reshape_3d(ctx, conv.bias->tensor, 1, conv.out_channels, 1));
        }
        return y;
    }
    core::ModuleBuildContext build_ctx = {};
    build_ctx.ggml = ctx;
    const auto input_bct = core::wrap_tensor(
        ggml_cont(ctx, input),
        core::TensorShape::from_dims({input->ne[2], input->ne[1], input->ne[0]}),
        GGML_TYPE_F32);
    return modules::Conv1dModule({
        conv.in_channels,
        conv.out_channels,
        conv.kernel,
        static_cast<int>(conv.stride),
        static_cast<int>(conv.padding),
        static_cast<int>(conv.dilation),
        conv.use_bias}).build(build_ctx, input_bct, make_conv1d_weights(build_ctx, conv)).tensor;
}

ggml_tensor * build_conv_transpose1d_bct_decoder(
    ggml_context * ctx,
    ggml_tensor * input,
    const KokoroWeights::WeightNormConvTranspose1dWeights & conv) {
    if (conv.groups != 1) {
        throw std::runtime_error("kokoro decoder conv_transpose1d requires groups == 1");
    }
    core::ModuleBuildContext build_ctx = {};
    build_ctx.ggml = ctx;
    const auto input_bct = core::wrap_tensor(
        ggml_cont(ctx, input),
        core::TensorShape::from_dims({input->ne[2], input->ne[1], input->ne[0]}),
        GGML_TYPE_F32);
    auto output_bct = modules::ConvTranspose1dModule({
        conv.in_channels,
        conv.out_channels,
        conv.kernel,
        static_cast<int>(conv.stride),
        0,
        1,
        conv.use_bias}).build(build_ctx, input_bct, make_conv_transpose1d_weights(build_ctx, conv));
    const int64_t cropped_len =
        (input->ne[0] - 1) * conv.stride - 2 * conv.padding + conv.kernel + conv.output_padding;
    const auto cropped = core::wrap_tensor(
        ggml_cont(
            ctx,
            ggml_view_3d(
                ctx,
                output_bct.tensor,
                cropped_len,
                conv.out_channels,
                1,
                output_bct.tensor->nb[1],
                output_bct.tensor->nb[2],
                static_cast<size_t>(conv.padding) * sizeof(float))),
        core::TensorShape::from_dims({1, conv.out_channels, cropped_len}),
        GGML_TYPE_F32);
    return cropped.tensor;
}

bool can_use_phase_shuffle_conv_transpose1d(const KokoroWeights::WeightNormConvTranspose1dWeights & conv) {
    return conv.groups == 1 &&
        conv.output_padding == 0 &&
        conv.kernel == conv.stride * 2 &&
        conv.padding > 0 &&
        conv.padding < conv.stride;
}

ggml_tensor * build_phase_shuffle_conv_transpose1d_bct_decoder(
    ggml_context * ctx,
    ggml_tensor * input,
    const KokoroWeights::WeightNormConvTranspose1dWeights & conv,
    bool allow_cpu_fastpath) {
    if (!can_use_phase_shuffle_conv_transpose1d(conv)) {
        throw std::runtime_error("kokoro decoder phase-shuffle conv transpose shape is unsupported");
    }
    if (!conv.phase_shuffle_conv) {
        throw std::runtime_error("kokoro decoder phase-shuffle conv was not prepared");
    }

    ggml_tensor * phases = build_decoder_conv1d_bct(ctx, input, *conv.phase_shuffle_conv, allow_cpu_fastpath);
    phases = ggml_reshape_4d(ctx, phases, phases->ne[0], conv.stride, conv.out_channels, 1);
    ggml_tensor * interleaved = ggml_cont(ctx, ggml_permute(ctx, phases, 1, 0, 2, 3));
    return ggml_reshape_3d(ctx, interleaved, input->ne[0] * conv.stride, conv.out_channels, 1);
}

struct DeterministicRng {
    uint64_t state = 0;
    bool has_spare = false;
    float spare = 0.0f;

    explicit DeterministicRng(uint64_t seed) : state(seed) {}

    uint32_t next_u32() {
        state = state * 6364136223846793005ULL + 1ULL;
        return static_cast<uint32_t>(state >> 32);
    }

    float uniform01() {
        return (static_cast<float>(next_u32()) + 0.5f) / 4294967296.0f;
    }

    float normal() {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        const float u1 = std::max(uniform01(), 1.0e-12f);
        const float u2 = uniform01();
        const float radius = std::sqrt(-2.0f * std::log(u1));
        const float theta = 2.0f * kPi * u2;
        spare = radius * std::sin(theta);
        has_spare = true;
        return radius * std::cos(theta);
    }
};

struct HarmonicConditioning {
    std::vector<float> features;
    int64_t feature_rows = 0;
    int64_t feature_cols = 0;
    int64_t valid_feature_cols = 0;
};

class SourceSignalGraphRuntime {
public:
    SourceSignalGraphRuntime(
        const KokoroWeights::GeneratorWeights & generator,
        ggml_backend_t backend,
        int n_threads)
        : generator_(&generator),
          backend_(backend),
          n_threads_(std::max(1, n_threads)) {}

    void run(
        const std::vector<float> & phase,
        const std::vector<float> & noise,
        const std::vector<float> & voiced,
        int64_t sample_count,
        int64_t harmonic_dims,
        std::vector<float> & output) {
        if (sample_count <= 0 || harmonic_dims <= 0) {
            throw std::runtime_error("Kokoro source graph dimensions must be positive");
        }
        if (static_cast<int64_t>(phase.size()) != sample_count * harmonic_dims ||
            static_cast<int64_t>(noise.size()) != sample_count * harmonic_dims ||
            static_cast<int64_t>(voiced.size()) != sample_count) {
            throw std::runtime_error("Kokoro source graph input shape mismatch");
        }
        prepare(sample_count, harmonic_dims);
        session_->run(phase, noise, voiced, output);
    }

private:
    struct Session {
        const KokoroWeights::GeneratorWeights * generator = nullptr;
        ggml_backend_t backend = nullptr;
        int n_threads = 1;
        int64_t sample_count = 0;
        int64_t harmonic_dims = 0;
        ggml_context * ctx = nullptr;
        ggml_tensor * phase_in = nullptr;
        ggml_tensor * noise_in = nullptr;
        ggml_tensor * voiced_in = nullptr;
        ggml_tensor * output = nullptr;
        ggml_cgraph * graph = nullptr;
        ggml_gallocr_t gallocr = nullptr;

        Session(
            const KokoroWeights::GeneratorWeights & generator_in,
            ggml_backend_t backend_in,
            int n_threads_in,
            int64_t sample_count_in,
            int64_t harmonic_dims_in)
            : generator(&generator_in),
              backend(backend_in),
              n_threads(std::max(1, n_threads_in)),
              sample_count(sample_count_in),
              harmonic_dims(harmonic_dims_in) {
            if (generator->source_linear.weight.empty() ||
                static_cast<int64_t>(generator->source_linear.weight.size()) != harmonic_dims ||
                (generator->source_linear.use_bias && generator->source_linear.bias.empty())) {
                throw std::runtime_error("kokoro decoder source affine weights are missing");
            }
            ggml_init_params params{
                /*.mem_size   =*/ 64ull * 1024ull * 1024ull,
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ctx = ggml_init(params);
            if (!ctx) {
                throw std::runtime_error("failed to initialize ggml context for Kokoro source graph");
            }
            try {
                phase_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, sample_count, harmonic_dims);
                noise_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, sample_count, harmonic_dims);
                voiced_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, sample_count);
                ggml_set_input(phase_in);
                ggml_set_input(noise_in);
                ggml_set_input(voiced_in);

                ggml_tensor * unvoiced = ggml_scale_bias(ctx, voiced_in, -1.0f, 1.0f);
                ggml_tensor * noise_amp = ggml_add(
                    ctx,
                    ggml_scale(ctx, voiced_in, generator->noise_std),
                    ggml_scale(ctx, unvoiced, generator->sine_amp / 3.0f));
                const float source_bias =
                    generator->source_linear.use_bias ? generator->source_linear.bias[0] : 0.0f;
                ggml_tensor * merged = ggml_scale_bias(
                    ctx,
                    ggml_view_1d(ctx, phase_in, sample_count, 0),
                    0.0f,
                    source_bias);
                for (int64_t h = 0; h < harmonic_dims; ++h) {
                    const size_t row_offset = static_cast<size_t>(h * sample_count) * sizeof(float);
                    ggml_tensor * phase_h = ggml_view_1d(ctx, phase_in, sample_count, row_offset);
                    ggml_tensor * noise_h = ggml_view_1d(ctx, noise_in, sample_count, row_offset);
                    ggml_tensor * base_sine = ggml_scale(ctx, ggml_sin(ctx, phase_h), generator->sine_amp);
                    ggml_tensor * voiced_sine = ggml_mul(ctx, base_sine, voiced_in);
                    ggml_tensor * noisy_sine = ggml_add(ctx, voiced_sine, ggml_mul(ctx, noise_amp, noise_h));
                    merged = ggml_add(
                        ctx,
                        merged,
                        ggml_scale(ctx, noisy_sine, generator->source_linear.weight[static_cast<size_t>(h)]));
                }
                output = ggml_tanh(ctx, merged);
                output = ggml_cont(ctx, output);
                set_graph_output(output);

                graph = ggml_new_graph_custom(ctx, 4096, false);
                ggml_build_forward_expand(graph, output);
                core::set_backend_threads(backend, n_threads);
                gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                if (gallocr == nullptr || !ggml_gallocr_alloc_graph(gallocr, graph)) {
                    throw std::runtime_error("failed to allocate Kokoro source graph tensors");
                }
            } catch (...) {
                if (gallocr) {
                    ggml_gallocr_free(gallocr);
                }
                if (ctx) {
                    ggml_free(ctx);
                }
                ctx = nullptr;
                throw;
            }
        }

        ~Session() {
            if (gallocr) {
                ggml_gallocr_free(gallocr);
            }
            if (ctx) {
                ggml_free(ctx);
            }
        }

        void run(
            const std::vector<float> & phase,
            const std::vector<float> & noise,
            const std::vector<float> & voiced,
            std::vector<float> & out) {
            const double upload_ms = measure_ms([&]() {
                ggml_backend_tensor_set(phase_in, phase.data(), 0, ggml_nbytes(phase_in));
                ggml_backend_tensor_set(noise_in, noise.data(), 0, ggml_nbytes(noise_in));
                ggml_backend_tensor_set(voiced_in, voiced.data(), 0, ggml_nbytes(voiced_in));
            });
            engine::debug::timing_log_scalar("kokoro.decoder.conditioning_source.graph.upload_ms", upload_ms);
            core::set_backend_threads(backend, n_threads);
            ggml_status status = GGML_STATUS_SUCCESS;
            const double compute_ms = measure_ms([&]() {
                status = engine::core::compute_backend_graph(backend, graph);
            });
            engine::debug::timing_log_scalar("kokoro.decoder.conditioning_source.graph.compute_ms", compute_ms);
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error(std::string("kokoro source graph compute failed: ") + ggml_status_to_string(status));
            }
            out.resize(static_cast<size_t>(sample_count));
            const double read_ms = measure_ms([&]() {
                ggml_backend_tensor_get(output, out.data(), 0, ggml_nbytes(output));
            });
            engine::debug::timing_log_scalar("kokoro.decoder.conditioning_source.graph.read_ms", read_ms);
        }
    };

    void prepare(int64_t sample_count, int64_t harmonic_dims) {
        if (session_ &&
            session_->sample_count == sample_count &&
            session_->harmonic_dims == harmonic_dims) {
            return;
        }
        session_.reset();
        session_ = std::make_unique<Session>(
            *generator_,
            backend_,
            n_threads_,
            sample_count,
            harmonic_dims);
    }

    const KokoroWeights::GeneratorWeights * generator_ = nullptr;
    ggml_backend_t backend_ = nullptr;
    int n_threads_ = 1;
    std::unique_ptr<Session> session_;
};

class ConditioningGraphRuntime {
public:
    ConditioningGraphRuntime(
        const KokoroWeights::GeneratorWeights & generator,
        ggml_backend_t backend,
        int64_t decoder_frame_capacity,
        int64_t conditioning_frame_capacity,
        int n_threads,
        bool use_device_backend)
        : generator_(&generator),
          n_threads_(std::max(1, n_threads)),
          session_(std::make_unique<Session>(
              generator,
              backend,
              decoder_frame_capacity,
              conditioning_frame_capacity,
              n_threads_,
              use_device_backend)) {}

    const HarmonicConditioning & run(const std::vector<float> & f0_curve, DeterministicRng & rng) {
        return session_->run(f0_curve, rng);
    }

private:
    struct Session {
        const KokoroWeights::GeneratorWeights * generator = nullptr;
        ggml_backend_t backend = nullptr;
        int64_t decoder_frame_capacity = 0;
        int64_t conditioning_frame_capacity = 0;
        int64_t upsample_scale = 300;
        int64_t conditioning_sample_capacity = 0;
        int64_t harmonic_dims = 0;
        int n_threads = 1;
        bool use_device_backend = false;
        audio::STFTConfig stft_config = {};
        std::vector<float> source_signal;
        std::vector<float> valid_phase_coarse;
        std::vector<float> valid_phase_upsampled;
        std::vector<float> voiced_mask;
        std::vector<float> harmonic_noise;
        std::vector<float> valid_source_signal;
        HarmonicConditioning conditioning;
        std::unique_ptr<SourceSignalGraphRuntime> source_graph;

        Session(
            const KokoroWeights::GeneratorWeights & generator_in,
            ggml_backend_t backend_in,
            int64_t decoder_frame_capacity_in,
            int64_t conditioning_frame_capacity_in,
            int n_threads_in,
            bool use_device_backend_in)
            : generator(&generator_in),
              backend(backend_in),
              decoder_frame_capacity(decoder_frame_capacity_in),
              conditioning_frame_capacity(conditioning_frame_capacity_in),
              conditioning_sample_capacity(decoder_frame_capacity_in * upsample_scale),
              harmonic_dims(generator_in.harmonic_num + 1),
              n_threads(n_threads_in),
              use_device_backend(use_device_backend_in),
              stft_config{
                  generator_in.gen_istft_n_fft,
                  generator_in.gen_istft_hop_size,
                  generator_in.gen_istft_n_fft,
                  true,
                  audio::STFTPadMode::Reflect,
                  audio::STFTFamily::Kokoro,
              },
              source_signal(static_cast<size_t>(conditioning_sample_capacity), 0.0f) {
            conditioning.feature_rows = (stft_config.n_fft / 2 + 1) * 2;
            conditioning.feature_cols = conditioning_frame_capacity;
            conditioning.valid_feature_cols = 0;
            conditioning.features = make_zero_tensor_2d(conditioning.feature_rows, conditioning.feature_cols);
            if (use_device_backend) {
                source_graph = std::make_unique<SourceSignalGraphRuntime>(generator_in, backend, n_threads);
            }
        }

        const HarmonicConditioning & run(const std::vector<float> & f0_curve, DeterministicRng & rng) {
            const int64_t valid_decoder_frames = static_cast<int64_t>(f0_curve.size());
            if (valid_decoder_frames <= 0 || valid_decoder_frames > decoder_frame_capacity) {
                throw std::runtime_error("Kokoro conditioning graph input frame count exceeds prepared capacity");
            }
            const double source_ms = measure_ms([&]() {
                synthesize_source_signal(f0_curve, valid_decoder_frames, rng);
            });
            const double stft_ms = measure_ms([&]() {
                compute_conditioning_features(valid_decoder_frames);
            });
            engine::debug::timing_log_scalar("kokoro.decoder.conditioning_source_ms", source_ms);
            engine::debug::timing_log_scalar("kokoro.decoder.conditioning_stft_ms", stft_ms);
            return conditioning;
        }

        void synthesize_source_signal(
            const std::vector<float> & f0_curve,
            int64_t valid_decoder_frames,
            DeterministicRng & rng) {
            const int64_t valid_sample_count = valid_decoder_frames * upsample_scale;
            for (int64_t h = 1; h < harmonic_dims; ++h) {
                (void) rng.uniform01();
            }
            valid_phase_coarse.resize(static_cast<size_t>(harmonic_dims * valid_decoder_frames));
#ifdef _OPENMP
            #pragma omp parallel for if(harmonic_dims >= 4)
#endif
            for (int64_t h = 0; h < harmonic_dims; ++h) {
                const float harmonic = static_cast<float>(h + 1);
                float accumulated_phase = 0.0f;
                for (int64_t t = 0; t < valid_decoder_frames; ++t) {
                    accumulated_phase +=
                        std::fmod(
                            (f0_curve[static_cast<size_t>(t)] * harmonic) /
                                static_cast<float>(generator->sampling_rate),
                            1.0f);
                    const float phase = accumulated_phase * 2.0f * kPi;
                    tensor_at(valid_phase_coarse, h, t, valid_decoder_frames) =
                        phase * static_cast<float>(upsample_scale);
                }
            }
            harmonic_noise.resize(static_cast<size_t>(harmonic_dims * valid_sample_count));
            for (float & value : harmonic_noise) {
                value = rng.normal();
            }
            if (generator->source_linear.weight.empty() ||
                (generator->source_linear.use_bias && generator->source_linear.bias.empty())) {
                throw std::runtime_error("kokoro decoder source affine weights are missing");
            }
            valid_phase_upsampled.resize(static_cast<size_t>(harmonic_dims * valid_sample_count));
            voiced_mask.resize(static_cast<size_t>(valid_sample_count));
#ifdef _OPENMP
            #pragma omp parallel for if(valid_sample_count >= 4096)
#endif
            for (int64_t t = 0; t < valid_sample_count; ++t) {
                const int64_t frame = std::min<int64_t>(t / upsample_scale, valid_decoder_frames - 1);
                const float uv_t =
                    f0_curve[static_cast<size_t>(frame)] > generator->voiced_threshold ? 1.0f : 0.0f;
                voiced_mask[static_cast<size_t>(t)] = uv_t;
                const float src = (static_cast<float>(t) + 0.5f) / static_cast<float>(upsample_scale) - 0.5f;
                int64_t left = 0;
                int64_t right = 0;
                float frac = 0.0f;
                if (src >= static_cast<float>(valid_decoder_frames - 1)) {
                    left = valid_decoder_frames - 1;
                    right = valid_decoder_frames - 1;
                } else if (src > 0.0f) {
                    left = static_cast<int64_t>(std::floor(src));
                    right = left + 1;
                    frac = src - static_cast<float>(left);
                }
                for (int64_t h = 0; h < harmonic_dims; ++h) {
                    tensor_at(valid_phase_upsampled, h, t, valid_sample_count) =
                        tensor_at(valid_phase_coarse, h, left, valid_decoder_frames) * (1.0f - frac) +
                        tensor_at(valid_phase_coarse, h, right, valid_decoder_frames) * frac;
                }
            }
            if (source_graph) {
                source_graph->run(
                    valid_phase_upsampled,
                    harmonic_noise,
                    voiced_mask,
                    valid_sample_count,
                    harmonic_dims,
                    source_signal);
                return;
            }
            const float source_bias =
                generator->source_linear.use_bias ? generator->source_linear.bias[0] : 0.0f;
#ifdef _OPENMP
            #pragma omp parallel for if(valid_sample_count >= 4096)
#endif
            for (int64_t t = 0; t < valid_sample_count; ++t) {
                float merged = source_bias;
                const float uv_t = voiced_mask[static_cast<size_t>(t)];
                const float noise_amp = uv_t * generator->noise_std + (1.0f - uv_t) * generator->sine_amp / 3.0f;
                for (int64_t h = 0; h < harmonic_dims; ++h) {
                    const float base_sine =
                        std::sin(tensor_at(valid_phase_upsampled, h, t, valid_sample_count)) * generator->sine_amp;
                    const float noisy_sine =
                        base_sine * uv_t +
                        noise_amp * tensor_at(harmonic_noise, h, t, valid_sample_count);
                    merged += generator->source_linear.weight[static_cast<size_t>(h)] * noisy_sine;
                }
                source_signal[static_cast<size_t>(t)] = std::tanh(merged);
            }
        }

        void compute_conditioning_features(int64_t valid_decoder_frames) {
            const int64_t valid_sample_count = valid_decoder_frames * upsample_scale;
            const auto & window = audio::get_cached_stft_window(stft_config);
            valid_source_signal.assign(source_signal.begin(), source_signal.begin() + valid_sample_count);
            const audio::AudioTensor complex = audio::STFT().compute_complex(
                valid_source_signal,
                window,
                1,
                valid_sample_count,
                stft_config,
                static_cast<size_t>(n_threads));
            const int64_t bins = complex.shape[1];
            const int64_t frames = complex.shape[2];
            if (conditioning.feature_rows != bins * 2 || frames > conditioning.feature_cols) {
                throw std::runtime_error("kokoro conditioning STFT output exceeds prepared capacity");
            }
            conditioning.valid_feature_cols = frames;
            std::fill(conditioning.features.begin(), conditioning.features.end(), 0.0f);
#ifdef _OPENMP
            #pragma omp parallel for collapse(2) if(bins * frames >= 4096)
#endif
            for (int64_t bin = 0; bin < bins; ++bin) {
                for (int64_t frame = 0; frame < frames; ++frame) {
                    const size_t base = static_cast<size_t>(((bin * frames) + frame) * 2);
                    const float re = complex.values[base];
                    const float im = complex.values[base + 1];
                    tensor_at(conditioning.features, bin, frame, conditioning.feature_cols) = std::sqrt(re * re + im * im);
                    tensor_at(conditioning.features, bin + bins, frame, conditioning.feature_cols) = std::atan2(im, re);
                }
            }
        }
    };

    const KokoroWeights::GeneratorWeights * generator_ = nullptr;
    int n_threads_ = 1;
    std::unique_ptr<Session> session_;
};

struct GeneratorGraphStage {
    const KokoroWeights::Conv1dWeights * noise_conv = nullptr;
    const KokoroWeights::GeneratorResBlockWeights * noise_res = nullptr;
    const KokoroWeights::WeightNormConvTranspose1dWeights * up = nullptr;
    std::array<const KokoroWeights::GeneratorResBlockWeights *, 3> resblocks{};
    bool reflect_pad = false;
};

ggml_tensor * build_generator_resblock(
    ggml_context * ctx,
    ggml_tensor * x,
    const KokoroWeights::GeneratorResBlockWeights & block,
    const core::TensorValue & style,
    bool allow_cpu_fastpath,
    std::vector<TimeMaskInputs> & time_masks,
    bool use_time_masks) {
    ggml_tensor * current = x;
    for (size_t i = 0; i < block.convs1.size(); ++i) {
        ggml_tensor * xt = build_adaptive_instance_norm_bct_decoder(
            ctx, current, block.adain1[i], style, time_masks, use_time_masks, allow_cpu_fastpath);
        xt = build_snake1d_bct_decoder(ctx, xt, block.alpha1[i], allow_cpu_fastpath);
        xt = build_decoder_conv1d_bct(ctx, xt, block.convs1[i], allow_cpu_fastpath);
        xt = build_adaptive_instance_norm_bct_decoder(
            ctx, xt, block.adain2[i], style, time_masks, use_time_masks, allow_cpu_fastpath);
        xt = build_snake1d_bct_decoder(ctx, xt, block.alpha2[i], allow_cpu_fastpath);
        xt = build_decoder_conv1d_bct(ctx, xt, block.convs2[i], allow_cpu_fastpath);
        current = ggml_add(ctx, xt, current);
    }
    return current;
}

struct GeneratorGraphSession {
    const KokoroWeights::GeneratorWeights * weights = nullptr;
    int64_t decoder_frame_capacity = 0;
    int64_t conditioning_frame_capacity = 0;
    int64_t style_dim = 0;
    int n_threads = 1;
    bool use_device_backend = false;
    ggml_context * ctx = nullptr;
    ggml_tensor * decoder_x_in = nullptr;
    ggml_tensor * conditioning_in = nullptr;
    ggml_tensor * style_in = nullptr;
    ggml_tensor * output = nullptr;
    std::vector<TimeMaskInputs> time_masks;
    ggml_cgraph * graph = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t gallocr = nullptr;
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> blas{nullptr, ggml_backend_free};
    std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> scheduler{nullptr, ggml_backend_sched_free};

    GeneratorGraphSession(
        const KokoroWeights::GeneratorWeights & weights_in,
        ggml_backend_t backend_in,
        const std::vector<GeneratorGraphStage> & stages,
        int64_t decoder_frame_capacity_in,
        int64_t conditioning_frame_capacity_in,
        int64_t style_dim_in,
        int n_threads_in,
        bool use_device_backend_in)
        : weights(&weights_in),
          decoder_frame_capacity(decoder_frame_capacity_in),
          conditioning_frame_capacity(conditioning_frame_capacity_in),
          style_dim(style_dim_in),
          n_threads(n_threads_in),
          use_device_backend(use_device_backend_in),
          backend(backend_in) {
        ggml_init_params params{
            /*.mem_size   =*/ 256ull * 1024ull * 1024ull,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx = ggml_init(params);
        if (!ctx) {
            throw std::runtime_error("failed to initialize ggml context for Kokoro generator graph");
        }

        try {
            const bool allow_cpu_fastpath = !use_device_backend;
            // All generator convolutions share conv_weight_type. Preserve the existing
            // non-F32 convolution path instead of asking BLAS to dequantize it.
            if (!use_device_backend && weights->conv_post.weight.type == GGML_TYPE_F32 &&
                ggml_backend_reg_by_name("BLAS")) {
                blas.reset(ggml_backend_init_by_name("BLAS", nullptr));
                if (!blas) throw std::runtime_error("Kokoro generator BLAS initialization failed");
                const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(blas.get()));
                const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
                if (!set_threads) throw std::runtime_error("Kokoro BLAS backend has no thread control");
                set_threads(blas.get(), n_threads);
            }
            engine::debug::trace_log_scalar("kokoro.decoder.generator.blas_enabled", static_cast<bool>(blas));

            decoder_x_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, decoder_frame_capacity, 512, 1);
            conditioning_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, conditioning_frame_capacity, 22, 1);
            style_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, style_dim, 1);
            ggml_set_input(decoder_x_in);
            ggml_set_input(conditioning_in);
            ggml_set_input(style_in);
            const auto style = core::wrap_tensor(
                style_in,
                core::TensorShape::from_dims({1, style_dim}),
                GGML_TYPE_F32);

            ggml_tensor * current = decoder_x_in;
            for (size_t i = 0; i < stages.size(); ++i) {
                const GeneratorGraphStage & stage = stages[i];
                ggml_tensor * source = build_decoder_conv1d_bct(ctx, conditioning_in, *stage.noise_conv, allow_cpu_fastpath);
                source = build_generator_resblock(
                    ctx,
                    source,
                    *stage.noise_res,
                    style,
                    allow_cpu_fastpath,
                    time_masks,
                    false);

                ggml_tensor * x = ggml_leaky_relu(ctx, current, 0.1f, false);
                x = (use_device_backend || blas)
                    ? build_phase_shuffle_conv_transpose1d_bct_decoder(ctx, x, *stage.up, allow_cpu_fastpath)
                    : build_conv_transpose1d_bct_decoder(ctx, x, *stage.up);
                if (stage.reflect_pad) {
                    x = reflect_pad_left_1_bct_decoder(ctx, x);
                }
                x = ggml_add(ctx, x, source);

                ggml_tensor * stage_sum = nullptr;
                for (size_t j = 0; j < stage.resblocks.size(); ++j) {
                    ggml_tensor * block = build_generator_resblock(
                        ctx,
                        x,
                        *stage.resblocks[j],
                        style,
                        allow_cpu_fastpath,
                        time_masks,
                        false);
                    stage_sum = stage_sum == nullptr ? block : ggml_add(ctx, stage_sum, block);
                }
                current = ggml_scale(ctx, stage_sum, 1.0f / 3.0f);
            }

            current = ggml_leaky_relu(ctx, current, 0.01f, false);
            output = build_decoder_conv1d_bct(ctx, current, weights->conv_post, allow_cpu_fastpath);
            output = ggml_cont(ctx, output);
            set_graph_output(output);

            graph = ggml_new_graph_custom(ctx, 65536, false);
            ggml_build_forward_expand(graph, output);

            core::set_backend_threads(backend, n_threads);
            const double alloc_ms = measure_ms([&]() {
                if (blas) {
                    ggml_backend_t backends[] = {blas.get(), backend};
                    scheduler.reset(ggml_backend_sched_new(backends, nullptr, 2, ggml_graph_size(graph), false, false));
                    if (!scheduler) throw std::runtime_error("Kokoro BLAS scheduler creation failed");
                    if (!ggml_backend_sched_alloc_graph(scheduler.get(), graph))
                        throw std::runtime_error("Kokoro generator scheduled allocation failed");
                } else {
                    gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                    if (gallocr != nullptr && !ggml_gallocr_alloc_graph(gallocr, graph)) {
                        ggml_gallocr_free(gallocr);
                        gallocr = nullptr;
                    }
                }
            });
            if (!scheduler && gallocr == nullptr) {
                throw std::runtime_error(
                    std::string("failed to allocate Kokoro generator graph ") +
                    (use_device_backend ? "device" : "host") +
                    " tensors");
            }
            if (scheduler) {
                int blas_nodes = 0;
                for (int i = 0; i < ggml_graph_n_nodes(graph); ++i)
                    blas_nodes += ggml_graph_node(graph, i)->op == GGML_OP_MUL_MAT &&
                        ggml_backend_sched_get_tensor_backend(scheduler.get(), ggml_graph_node(graph, i)) == blas.get();
                engine::debug::trace_log_scalar("kokoro.decoder.generator.blas_matmul_nodes", blas_nodes);
            }
            const double materialize_ms = measure_ms([&]() {
                std::vector<float> decoder(static_cast<size_t>(512 * decoder_frame_capacity), 0.0f);
                std::vector<float> conditioning(static_cast<size_t>(22 * conditioning_frame_capacity), 0.0f);
                std::vector<float> style(static_cast<size_t>(style_dim), 0.0f);
                ggml_backend_tensor_set(decoder_x_in, decoder.data(), 0, ggml_nbytes(decoder_x_in));
                ggml_backend_tensor_set(conditioning_in, conditioning.data(), 0, ggml_nbytes(conditioning_in));
                ggml_backend_tensor_set(style_in, style.data(), 0, ggml_nbytes(style_in));
                upload_time_masks(time_masks, decoder_frame_capacity, decoder_frame_capacity);
            });
            engine::debug::timing_log_scalar("kokoro.graph.build.decoder_generator_alloc_ms", alloc_ms);
            engine::debug::timing_log_scalar("kokoro.graph.build.decoder_generator_materialize_ms", materialize_ms);
        } catch (...) {
            scheduler.reset();
            if (gallocr) {
                ggml_gallocr_free(gallocr);
            }
            if (ctx) {
                ggml_free(ctx);
            }
            ctx = nullptr;
            throw;
        }
    }

    ~GeneratorGraphSession() {
        scheduler.reset();
        if (gallocr) {
            ggml_gallocr_free(gallocr);
        }
        if (ctx) {
            ggml_free(ctx);
        }
    }

    std::vector<float> run(
        const std::vector<float> * decoder_x,
        int64_t decoder_x_rows,
        int64_t decoder_x_cols,
        const ggml_tensor * decoder_x_tensor,
        const HarmonicConditioning & conditioning,
        const std::vector<float> & style) {
        if (decoder_x_tensor == nullptr) {
            if (decoder_x == nullptr || decoder_x_rows != 512 || decoder_x_cols != decoder_frame_capacity) {
                throw std::runtime_error("Kokoro generator decoder input shape does not match exact graph capacity");
            }
        } else if (decoder_x_tensor->ne[1] != 512 ||
                   decoder_x_tensor->ne[0] != decoder_frame_capacity ||
                   decoder_x_cols != decoder_frame_capacity) {
            throw std::runtime_error("Kokoro generator decoder backend tensor shape does not match exact graph capacity");
        }

        if (conditioning.feature_rows != 22 ||
            conditioning.feature_cols != conditioning_frame_capacity ||
            conditioning.valid_feature_cols != conditioning_frame_capacity) {
            throw std::runtime_error("Kokoro generator conditioning shape does not match exact graph capacity");
        }

        double decoder_upload_ms = 0.0;
        if (decoder_x_tensor != nullptr &&
            decoder_x_tensor->ne[0] == decoder_frame_capacity &&
            decoder_x_cols == decoder_frame_capacity) {
            decoder_upload_ms = measure_ms([&]() {
                ggml_backend_tensor_copy(decoder_x_tensor, decoder_x_in);
            });
        } else {
            const int64_t valid_decoder_frames = decoder_x_cols;
            std::vector<float> padded_decoder(static_cast<size_t>(512 * decoder_frame_capacity), 0.0f);
            if (decoder_x_tensor != nullptr) {
                const int64_t source_frames = decoder_x_tensor->ne[0];
                std::vector<float> source_decoder(static_cast<size_t>(512 * source_frames), 0.0f);
                ggml_backend_tensor_get(
                    decoder_x_tensor,
                    source_decoder.data(),
                    0,
                    static_cast<size_t>(512 * source_frames) * sizeof(float));
                for (int64_t channel = 0; channel < 512; ++channel) {
                    std::memcpy(
                        padded_decoder.data() + static_cast<ptrdiff_t>(channel * decoder_frame_capacity),
                        source_decoder.data() + static_cast<ptrdiff_t>(channel * source_frames),
                        static_cast<size_t>(valid_decoder_frames) * sizeof(float));
                }
            } else {
                for (int64_t channel = 0; channel < 512; ++channel) {
                    std::memcpy(
                        padded_decoder.data() + static_cast<ptrdiff_t>(channel * decoder_frame_capacity),
                        decoder_x->data() + static_cast<ptrdiff_t>(channel * valid_decoder_frames),
                        static_cast<size_t>(valid_decoder_frames) * sizeof(float));
                }
            }
            decoder_upload_ms = measure_ms([&]() {
                ggml_backend_tensor_set(decoder_x_in, padded_decoder.data(), 0, ggml_nbytes(decoder_x_in));
            });
        }
        engine::debug::timing_log_scalar("kokoro.decoder.generator.decoder_upload_ms", decoder_upload_ms);
        const double conditioning_upload_ms = measure_ms([&]() {
            ggml_backend_tensor_set(conditioning_in, conditioning.features.data(), 0, ggml_nbytes(conditioning_in));
        });
        engine::debug::timing_log_scalar("kokoro.decoder.generator.conditioning_upload_ms", conditioning_upload_ms);
        const double style_upload_ms = measure_ms([&]() {
            ggml_backend_tensor_set(style_in, style.data(), 0, ggml_nbytes(style_in));
            upload_time_masks(time_masks, decoder_x_cols, decoder_frame_capacity);
        });
        engine::debug::timing_log_scalar("kokoro.decoder.generator.style_upload_ms", style_upload_ms);
        core::set_backend_threads(backend, n_threads);
        ggml_status status = GGML_STATUS_SUCCESS;
        const double compute_ms = measure_ms([&]() {
            if (scheduler) {
                status = core::cancel_dispatch_check(backend) ? GGML_STATUS_ABORTED
                    : ggml_backend_sched_graph_compute(scheduler.get(), graph);
            } else {
                status = engine::core::compute_backend_graph(backend, graph);
            }
        });
        engine::debug::timing_log_scalar("kokoro.decoder.generator.graph.compute_ms", compute_ms);
        if (status != GGML_STATUS_SUCCESS) {
            throw std::runtime_error(std::string("kokoro generator graph compute failed: ") + ggml_status_to_string(status));
        }

        std::vector<float> out(static_cast<size_t>(ggml_nelements(output)), 0.0f);
        const double output_read_ms = measure_ms([&]() {
            ggml_backend_tensor_get(output, out.data(), 0, ggml_nbytes(output));
        });
        engine::debug::timing_log_scalar("kokoro.decoder.generator.output_read_ms", output_read_ms);
        return out;
    }
};

class GeneratorGraphRuntime {
public:
    GeneratorGraphRuntime(
        const KokoroWeights::GeneratorWeights & generator,
        int64_t style_dim,
        ggml_backend_t backend,
        int n_threads,
        bool use_device_backend)
        : generator_(&generator),
          style_dim_(style_dim),
          backend_(backend),
          n_threads_(std::max(1, n_threads)),
          use_device_backend_(use_device_backend) {
        if (generator.noise_convs.size() != generator.ups.size() ||
            generator.noise_res.size() != generator.ups.size() ||
            generator.resblocks.size() != generator.ups.size() * 3) {
            throw std::runtime_error("Kokoro generator weight layout is inconsistent");
        }
        stages_.reserve(generator.ups.size());
        for (size_t i = 0; i < generator.ups.size(); ++i) {
            GeneratorGraphStage stage;
            stage.noise_conv = &generator.noise_convs[i];
            stage.noise_res = &generator.noise_res[i];
            stage.up = &generator.ups[i];
            stage.resblocks = {
                &generator.resblocks[i * 3 + 0],
                &generator.resblocks[i * 3 + 1],
                &generator.resblocks[i * 3 + 2],
            };
            stage.reflect_pad = (i + 1 == generator.ups.size());
            stages_.push_back(stage);
        }
    }

    void prepare(int64_t decoder_frame_capacity, int64_t conditioning_frame_capacity) {
        if (decoder_frame_capacity <= 0 || conditioning_frame_capacity <= 0) {
            throw std::runtime_error("Kokoro generator graph capacity must be positive");
        }
        if (decoder_frame_capacity_ == decoder_frame_capacity &&
            conditioning_frame_capacity_ == conditioning_frame_capacity &&
            session_ != nullptr) {
            return;
        }
        session_.reset();
        decoder_frame_capacity_ = decoder_frame_capacity;
        conditioning_frame_capacity_ = conditioning_frame_capacity;
        session_ = std::make_unique<GeneratorGraphSession>(
            *generator_,
            backend_,
            stages_,
            decoder_frame_capacity_,
            conditioning_frame_capacity_,
            style_dim_,
            n_threads_,
            use_device_backend_);
    }

    std::vector<float> run(
        const std::vector<float> & decoder_x,
        int64_t decoder_x_rows,
        int64_t decoder_x_cols,
        const ggml_tensor * decoder_x_tensor,
        const HarmonicConditioning & conditioning,
        const std::vector<float> & style) {
        return session_->run(
            decoder_x_tensor ? nullptr : &decoder_x,
            decoder_x_rows,
            decoder_x_cols,
            decoder_x_tensor,
            conditioning,
            style);
    }

private:
    const KokoroWeights::GeneratorWeights * generator_ = nullptr;
    int64_t style_dim_ = 0;
    ggml_backend_t backend_ = nullptr;
    int64_t decoder_frame_capacity_ = 0;
    int64_t conditioning_frame_capacity_ = 0;
    int n_threads_ = 1;
    bool use_device_backend_ = false;
    std::vector<GeneratorGraphStage> stages_;
    std::unique_ptr<GeneratorGraphSession> session_;
};

}  // namespace

struct KokoroIstftNetDecoderRuntime::Impl {
    std::shared_ptr<const KokoroWeights> weights;
    int n_threads = 1;
    bool use_device_backend = false;
    uint64_t rng_seed = 0;
    ggml_backend_t backend = nullptr;
    audio::STFTConfig inverse_stft_config;
    std::unique_ptr<ConditioningGraphRuntime> conditioning_graph;
    GeneratorGraphRuntime generator_graph;
#ifdef ENGINE_HAVE_NEON
    std::unique_ptr<KokoroNeonGenerator> neon_generator;
#endif
    // Selected by `kokoro_tts.exec_plan.generator`: the generator stage runs on
    // the NPU, so the ggml generator graph is never prepared.
    std::unique_ptr<engine::models::kokoro_tts::KokoroTtsRknnGenerator> rknn_generator;
    // Set by exec_plan.generator.params.gain: the ggml generator graph stays prepared to
    // render one full-length CPU decode per utterance, whose loudness corrects each NPU
    // window (see KokoroTtsRknnGenerator::run's `reference`).
    bool rknn_generator_gain = false;

    Impl(
        std::shared_ptr<const KokoroWeights> weights_in,
        ggml_backend_t backend_in,
        int n_threads_in,
        bool use_device_backend_in,
        uint64_t rng_seed_in,
        KokoroIstftNetDecoderCapacityContract contract_in,
        const std::string & rknn_generator_path = {},
        int64_t rknn_generator_overlap = 0,
        bool rknn_generator_gain_in = false,
        bool use_neon_generator = false)
        : weights(std::move(weights_in)),
          n_threads(std::max(1, n_threads_in)),
          use_device_backend(use_device_backend_in),
          rng_seed(rng_seed_in),
          backend(backend_in),
          inverse_stft_config({
              weights->decoder.generator.gen_istft_n_fft,
              weights->decoder.generator.gen_istft_hop_size,
              weights->decoder.generator.gen_istft_n_fft,
              true,
              audio::STFTPadMode::Reflect,
              audio::STFTFamily::Kokoro,
          }),
          generator_graph(weights->decoder.generator, weights->style_dim, backend, n_threads, use_device_backend),
          rknn_generator_gain(rknn_generator_gain_in) {
        if (use_neon_generator) {
#ifdef ENGINE_HAVE_NEON
            if (use_device_backend) throw std::runtime_error("Kokoro NEON generator requires CPU");
            neon_generator = std::make_unique<KokoroNeonGenerator>(weights->decoder.generator, int(weights->style_dim));
#else
            throw std::runtime_error("Kokoro NEON generator requires ENGINE_ENABLE_NEON=ON");
#endif
        }
        if (!rknn_generator_path.empty()) {
            const auto & gen = weights->decoder.generator;
            int64_t per_frame = gen.gen_istft_hop_size;
            for (const auto & up : gen.ups) {
                per_frame *= up.stride;
            }
            rknn_generator = std::make_unique<engine::models::kokoro_tts::KokoroTtsRknnGenerator>(
                rknn_generator_path,
                int64_t{512},
                (gen.gen_istft_n_fft / 2 + 1) * 2,
                per_frame,
                rknn_generator_overlap);
        }
        prepare(contract_in);
    }

    void prepare(KokoroIstftNetDecoderCapacityContract contract) {
        conditioning_graph.reset();
        conditioning_graph = std::make_unique<ConditioningGraphRuntime>(
            weights->decoder.generator,
            backend,
            contract.decoder_frames,
            contract.conditioning_frames,
            n_threads,
            use_device_backend);
#ifdef ENGINE_HAVE_NEON
        if (neon_generator) return;
#endif
        if (rknn_generator != nullptr && !rknn_generator_gain) {
            // The generator stage runs on the NPU; its ggml graph, arena and dequantized
            // weights are all dead weight. The gain knob is the exception: it renders a
            // full-length decode that the NPU windows are corrected against.
            return;
        }
        generator_graph.prepare(
            contract.decoder_frames,
            contract.conditioning_frames);
    }
};

KokoroIstftNetDecoderRuntime::KokoroIstftNetDecoderRuntime(
    std::shared_ptr<const KokoroWeights> weights,
    ggml_backend_t backend,
    int n_threads,
    bool use_device_backend,
    uint64_t rng_seed,
    KokoroIstftNetDecoderCapacityContract contract,
    const std::string & rknn_generator_path,
    int64_t rknn_generator_overlap,
    bool rknn_generator_gain,
    bool neon_generator)
    : impl_(std::make_unique<Impl>(
          std::move(weights),
          backend,
          n_threads,
          use_device_backend,
          rng_seed,
          contract,
          rknn_generator_path,
          rknn_generator_overlap,
          rknn_generator_gain, neon_generator)) {}

KokoroIstftNetDecoderRuntime::~KokoroIstftNetDecoderRuntime() = default;

void KokoroIstftNetDecoderRuntime::set_seed(uint64_t seed) {
    impl_->rng_seed = seed;
}

void KokoroIstftNetDecoderRuntime::prepare(KokoroIstftNetDecoderCapacityContract contract) {
    impl_->prepare(contract);
}

std::vector<float> KokoroIstftNetDecoderRuntime::decode(
    const PredictorOutputs & predictor,
    const std::vector<float> & ref_s) {
    if (static_cast<int64_t>(ref_s.size()) != 256) {
        throw std::runtime_error("Kokoro decoder requires ref_s with 256 elements");
    }

    const std::vector<float> style_decoder(ref_s.begin(), ref_s.begin() + 128);
    DeterministicRng rng(impl_->rng_seed);
    double conditioning_ms = 0.0;
    double generator_ms = 0.0;
    double istft_ms = 0.0;
    const HarmonicConditioning * conditioning = nullptr;
    conditioning_ms = measure_ms([&]() {
        conditioning = &impl_->conditioning_graph->run(predictor.f0_curve, rng);
    });

    std::vector<float> generator_output;
    int64_t generator_output_cols = 0;
    const int64_t bins = impl_->inverse_stft_config.n_fft / 2 + 1;
    generator_ms = measure_ms([&]() {
#ifdef ENGINE_HAVE_NEON
        if (impl_->neon_generator) {
            generator_output = impl_->neon_generator->run(read_decoder_x(predictor), int(predictor.decoder_x_cols),
                conditioning->features, int(conditioning->feature_cols), style_decoder, impl_->n_threads).values;
            generator_output_cols = static_cast<int64_t>(generator_output.size()) / bins / 2;
            return;
        }
#endif
        if (impl_->rknn_generator != nullptr) {
            const std::vector<float> decoder_x = read_decoder_x(predictor);
            // The conditioning is measured in spectrogram columns (60 per latent frame plus
            // the reflect pad); the generator window is measured in latent frames.
            const int64_t columns_per_frame = impl_->rknn_generator->columns_per_frame();
            const int64_t latent_frames = (conditioning->valid_feature_cols - 1) / columns_per_frame;
            // The gain knob's reference: one full-length CPU decode, whose per-window
            // loudness the NPU windows are corrected toward.
            std::vector<float> full_out;
            if (impl_->rknn_generator_gain) {
                full_out = impl_->generator_graph.run(
                    predictor.decoder_x,
                    predictor.decoder_x_rows,
                    predictor.decoder_x_cols,
                    predictor.decoder_x_tensor,
                    *conditioning,
                    style_decoder);
            }
            generator_output = impl_->rknn_generator->run(
                decoder_x.data(),
                predictor.decoder_x_cols,
                conditioning->features.data(),
                conditioning->feature_cols,
                style_decoder.data(),
                latent_frames,
                impl_->rknn_generator_gain ? full_out.data() : nullptr);
            generator_output_cols = latent_frames * columns_per_frame + 1;
            return;
        }
        generator_output = impl_->generator_graph.run(
            predictor.decoder_x,
            predictor.decoder_x_rows,
            predictor.decoder_x_cols,
            predictor.decoder_x_tensor,
            *conditioning,
            style_decoder);
        generator_output_cols = static_cast<int64_t>(generator_output.size()) / bins / 2;
    });
    const int64_t generated_frames = generator_output_cols;
    const int64_t frames = conditioning->valid_feature_cols;
    if (frames <= 0 || frames > generated_frames) {
        throw std::runtime_error("Kokoro decoder valid spectrogram frame count exceeds generated output");
    }
    std::vector<float> waveform;
    istft_ms = measure_ms([&]() {
        std::vector<float> complex_spec(static_cast<size_t>(bins * frames * 2), 0.0f);
        for (int64_t f = 0; f < bins; ++f) {
            for (int64_t c = 0; c < frames; ++c) {
                const float mag = std::exp(generator_output[static_cast<size_t>(f * generated_frames + c)]);
                const float phase = std::sin(generator_output[static_cast<size_t>((f + bins) * generated_frames + c)]);
                const size_t base = static_cast<size_t>((f * frames + c) * 2);
                complex_spec[base] = mag * std::cos(phase);
                complex_spec[base + 1] = mag * std::sin(phase);
            }
        }
        const auto & window = audio::get_cached_stft_window(impl_->inverse_stft_config);
        const int64_t samples = impl_->inverse_stft_config.hop_length * (frames - 1);
        waveform = audio::ISTFT().compute(
            complex_spec,
            window,
            1,
            bins,
            frames,
            samples,
            impl_->inverse_stft_config).values;
    });
    const int64_t valid_waveform_samples =
        impl_->inverse_stft_config.hop_length * std::max<int64_t>(conditioning->valid_feature_cols - 1, 0);
    if (valid_waveform_samples < 0 || valid_waveform_samples > static_cast<int64_t>(waveform.size())) {
        throw std::runtime_error("Kokoro decoder valid waveform length exceeds generated output");
    }
    waveform.resize(static_cast<size_t>(valid_waveform_samples));
    engine::debug::timing_log_scalar("kokoro.decoder.conditioning_ms", conditioning_ms);
    engine::debug::timing_log_scalar("kokoro.decoder.generator_ms", generator_ms);
    engine::debug::timing_log_scalar("kokoro.decoder.istft_ms", istft_ms);

    return waveform;
}

}  // namespace kokoro_ggml
