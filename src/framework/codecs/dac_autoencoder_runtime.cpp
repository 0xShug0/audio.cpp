#include "engine/framework/codecs/dac_autoencoder_runtime.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/streaming_conv_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace engine::codecs {
namespace {
namespace binding = modules::binding;
using core::ModuleBuildContext;
using core::TensorShape;
using core::TensorValue;
using modules::Conv1dWeights;
using Clock = std::chrono::steady_clock;
constexpr std::array<int, 3> dilations{1, 3, 9};

struct Residual {
    modules::Snake1dWeights alpha1, alpha2;
    Conv1dWeights dilated, pointwise;
};

struct Stage {
    std::array<Residual, dilations.size()> units;
    modules::Snake1dWeights alpha;
    modules::ChannelAffineWeights condition;
    Conv1dWeights down;
    modules::ConvTranspose1dWeights up;
    int stride = 0;
};

struct Weights {
    Conv1dWeights encoder_in, mean, decoder_in, projection, output;
    modules::Snake1dWeights encoder_alpha, final_alpha;
    std::vector<Stage> encoder, decoder;
};

using ResidualKeys = std::array<DacDecoderStageKeys::Unit, dilations.size()>;

ResidualKeys residual_keys(const std::string & prefix, size_t offset, bool named) {
    ResidualKeys keys;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (named) {
            const auto p = prefix + "residuals." + std::to_string(i) + ".";
            keys[i] = {p + "activation1", p + "conv1", p + "activation2", p + "conv2"};
        } else {
            const auto p = prefix + std::to_string(i + offset) + ".block.";
            keys[i] = {p + "0", p + "1", p + "2", p + "3"};
        }
    }
    return keys;
}

DacDecoderBinding standard_decoder_binding(const DacAutoencoderConfig & cfg) {
    DacDecoderBinding keys;
    const auto root = cfg.decoder_prefix + ".";
    const bool named = cfg.decoder_keys == DacDecoderKeys::NamedStages;
    keys.input = root + (named ? "input" : "0");
    size_t index = cfg.depthwise ? 2 : 1;
    keys.stages.resize(cfg.decoder_rates.size());
    for (auto & stage : keys.stages) {
        const auto prefix = named ? root + "stages." + std::to_string(index - 1) + "."
                                  : root + std::to_string(index) + ".block.";
        ++index;
        stage.activation = prefix + (named ? "activation" : "0");
        stage.upsample = prefix + (named ? "upsample" : "1");
        stage.residuals = residual_keys(prefix, 2, named);
    }
    keys.output_activation = root + (named ? "output_activation" : std::to_string(index));
    keys.output = root + (named ? "output" : std::to_string(index + 1));
    return keys;
}

Weights bind_weights(core::BackendWeightStore & store, const assets::TensorSource & source,
                     const DacAutoencoderConfig & cfg, const DacAutoencoderOptions & options) {
    const auto storage = options.weight_storage_type;
    Weights w;
    bool decoding = false;
    const auto standard = cfg.decoder_binding ? DacDecoderBinding{} : standard_decoder_binding(cfg);
    const auto & keys = cfg.decoder_binding ? *cfg.decoder_binding : standard;
    if (keys.stages.size() != cfg.decoder_rates.size())
        throw std::invalid_argument("DAC decoder bindings must match the upsampling stages");
    const auto compact_vector = [&](const std::string & name, int64_t channels) {
        const auto shape = channels == 1 ? std::vector<int64_t>{1} : std::vector<int64_t>{channels, 1};
        return source.require_f32(name, shape);
    };
    const auto conv = [&](const std::string & key, int64_t out, int64_t in, int kernel) {
        const auto type = decoding && kernel > 1 ? options.temporal_weight_storage.value_or(storage) : storage;
        if (decoding && keys.compact_vectors) {
            Conv1dWeights result;
            result.weight = out == 1
                ? store.load_tensor_as_shape(source, key + ".weight", type, {in, kernel}, TensorShape::from_dims({1, in, kernel}))
                : store.load_tensor(source, key + ".weight", type, {out, in, kernel});
            result.bias = store.make_f32(TensorShape::from_dims({out}), compact_vector(key + ".bias", out));
            return result;
        }
        return binding::conv1d_from_source_resolving_weight_norm(store, source, key, type, out, in, kernel, true);
    };
    const auto alpha = [&](const std::string & key, int64_t channels) {
        const bool reciprocal = cfg.reciprocal_snake || cfg.precompute_inverse_alpha;
        const auto read = [&](const char * suffix) {
            if (decoding && keys.compact_vectors) return compact_vector(key + suffix, channels);
            return source.require_f32(key + suffix, {1, channels, 1});
        };
        const auto bind = [&](std::vector<float> values) {
            if (!reciprocal)
                return store.make_f32(TensorShape::from_dims({channels}), std::move(values));
            // Bind broadcast-ready tensors so reshapes cannot split the CUDA Snake fusion.
            const auto batch = decoding ? cfg.decoder_batch : 1;
            values.resize(batch * channels);
            for (int64_t i = 1; i < batch; ++i)
                std::copy_n(values.begin(), channels, values.begin() + i * channels);
            return store.make_f32(TensorShape::from_dims({1, batch * channels, 1}), std::move(values));
        };
        if (cfg.precompute_inverse_alpha) {
            auto values = read(".alpha");
            modules::Snake1dWeights weights{bind(values)};
            for (auto & a : values) a = 1.0f / (a + 1.0e-9f);
            weights.inverse_alpha = bind(std::move(values));
            return weights;
        }
        modules::Snake1dWeights weights{bind(read(".alpha"))};
        if (cfg.reciprocal_snake) weights.inverse_alpha = bind(read(".inv_alpha"));
        return weights;
    };
    const auto residuals = [&](Stage & stage, const ResidualKeys & units, int64_t channels) {
        for (size_t i = 0; i < stage.units.size(); ++i) {
            auto & unit = stage.units[i];
            const auto & names = units[i];
            unit.alpha1 = alpha(names.activation1, channels);
            unit.dilated = conv(names.conv1, channels, cfg.depthwise ? 1 : channels, 7);
            unit.alpha2 = alpha(names.activation2, channels);
            unit.pointwise = conv(names.conv2, channels, channels, 1);
        }
    };
    if (!cfg.encoder_rates.empty()) {
        const auto root = cfg.encoder_prefix + ".block.";
        auto channels = cfg.encoder_dim;
        w.encoder_in = conv(root + "0", channels, 1, 7);
        for (auto rate : cfg.encoder_rates) {
            const auto p = root + std::to_string(w.encoder.size() + 1) + ".block.";
            auto & stage = w.encoder.emplace_back();
            stage.stride = static_cast<int>(rate);
            residuals(stage, residual_keys(p, 0, false), channels);
            stage.alpha = alpha(p + "3", channels);
            stage.down = conv(p + "4", 2 * channels, channels, 2 * stage.stride);
            channels *= 2;
        }
        if (cfg.encoder_final_snake) {
            w.encoder_alpha = alpha(root + std::to_string(w.encoder.size() + 1), channels);
            w.mean = conv(root + std::to_string(w.encoder.size() + 2), cfg.latent_dim, channels, 3);
        } else {
            w.mean = conv(cfg.encoder_prefix + ".fc_mu", cfg.latent_dim, channels, 3);
        }
    }

    decoding = true;
    auto channels = cfg.decoder_dim;
    w.decoder_in = conv(keys.input, cfg.depthwise ? cfg.latent_dim : channels, cfg.depthwise ? 1 : cfg.latent_dim, 7);
    if (cfg.depthwise)
        w.projection = conv(cfg.decoder_prefix + ".1", channels, cfg.latent_dim, 1);
    const auto & bins = cfg.sample_rate_bin_boundaries;
    const auto bucket = std::lower_bound(bins.begin(), bins.end(), cfg.output_sample_rate) - bins.begin();
    size_t index = cfg.depthwise ? 2 : 1;
    for (auto rate : cfg.decoder_rates) {
        const auto & names = keys.stages[w.decoder.size()];
        auto & stage = w.decoder.emplace_back();
        stage.stride = static_cast<int>(rate);
        if (!cfg.conditioning_prefix.empty()) {
            const auto read = [&](const char * name) {
                const auto key = cfg.conditioning_prefix + "." + std::to_string(index) + "." + name + ".weight";
                const auto table = source.require_f32(key, {static_cast<int64_t>(bins.size() + 1), channels});
                const auto first = table.begin() + bucket * channels;
                return store.make_from_f32(TensorShape::from_dims({1, channels, 1}),
                                           assets::TensorStorageType::F32,
                                           std::vector<float>(first, first + channels));
            };
            stage.condition = {read("scale_embed"), read("bias_embed")};
        }
        ++index;
        stage.alpha = alpha(names.activation, channels);
        const auto & up = names.upsample;
        const int kernel = 2 * stage.stride + (cfg.padding == DacPadding::Centered ? stage.stride % 2 : 0);
        if (options.prepack_col2im || keys.compact_vectors) {
            std::optional<std::string> bias;
            if (!keys.compact_vectors) bias = up + ".bias";
            stage.up = binding::conv_transpose1d_from_named_source(
                store, source, up + ".weight", bias, storage, options.prepack_col2im);
            if (keys.compact_vectors)
                stage.up.bias = store.make_f32(TensorShape::from_dims({channels / 2}), compact_vector(up + ".bias", channels / 2));
            core::validate_shape(stage.up.weight, TensorShape::from_dims({channels, channels / 2, kernel}), up.c_str());
        } else {
            stage.up = binding::conv_transpose1d_from_source_resolving_weight_norm(
                store, source, up, storage, channels, channels / 2, kernel, true);
        }
        channels /= 2;
        residuals(stage, names.residuals, channels);
    }
    w.final_alpha = alpha(keys.output_activation, channels);
    w.output = conv(keys.output, 1, channels, 7);
    store.upload();
    return w;
}

// Fuse the CPU pass while retaining the order of the epsilon-stabilized Snake operations.
void snake_cpu(ggml_tensor * dst, const ggml_tensor * x, const ggml_tensor * alpha, int ith, int nth, void *) {
    const int64_t channels = x->ne[1];
    const int64_t rows = channels * x->ne[2];
    for (int64_t row = rows * ith / nth; row < rows * (ith + 1) / nth; ++row) {
        const int64_t c = row % channels;
        const float a = static_cast<const float *>(alpha->data)[c];
        const float denom = a + 1.0e-9F;
        const auto * src = reinterpret_cast<const float *>(static_cast<const char *>(x->data) + c * x->nb[1] +
                                                           (row / channels) * x->nb[2]);
        auto * out = reinterpret_cast<float *>(static_cast<char *>(dst->data) + c * dst->nb[1] +
                                               (row / channels) * dst->nb[2]);
        for (int64_t t = 0; t < x->ne[0]; ++t) {
            const float ax = src[t] * a;
            const float s = std::sin(ax);
            const float square = s * s;
            out[t] = src[t] + square / denom;
        }
    }
}

struct Graph {
    core::PreparedGraph plan;
    ggml_tensor * input = nullptr;
    ggml_tensor * output = nullptr;
    int64_t capacity = 0;
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> updates;

    Graph(core::ExecutionContext & execution, const std::string & name, size_t bytes)
        : plan(execution, {name, bytes, 65536, 1u << 20}) {}

    TensorValue begin(int64_t channels, int64_t frames) {
        if (input) {
            plan.reset();
        }
        capacity = 0;
        auto x =
            core::make_tensor(plan.build_context(), GGML_TYPE_F32, TensorShape::from_dims({1, channels, frames}));
        input = x.tensor;
        ggml_set_input(input);
        return x;
    }

    TensorValue prepend_history(TensorValue x, int64_t count) {
        auto & ctx = plan.build_context();
        auto history = core::make_tensor(plan.persistent_build_context(), GGML_TYPE_F32,
                                         TensorShape::from_dims({1, x.shape.dims[1], count}));
        auto padded = modules::ConcatModule({2}).build(ctx, history, x);
        auto tail = modules::SliceModule({2, x.shape.dims[2], count}).build(ctx, padded);
        updates.emplace_back(ggml_cont(ctx.ggml, tail.tensor), history.tensor);
        return padded;
    }

    void finish(TensorValue x) {
        output = x.tensor;
        ggml_set_output(output);
        ggml_build_forward_expand(plan.graph(), output);
        if (!updates.empty()) {
            plan.allocate_persistent();
            plan.clear_persistent();
            for (const auto & update : updates) {
                ggml_set_output(update.first);
                ggml_build_forward_expand(plan.graph(), update.first);
            }
        }
        plan.allocate();
        capacity = input->ne[0];
    }

    void compute(const float * data) {
        ggml_backend_tensor_set(input, data, 0, ggml_nbytes(input));
        plan.compute();
        for (const auto & update : updates)
            ggml_backend_tensor_copy(update.first, update.second);
    }
};

// All three execution modes use the same residual and upsampling stages.
// Only incremental decoding reads and publishes convolution history.
struct Builder {
    ModuleBuildContext & ctx;
    const DacAutoencoderConfig & config;
    Graph * stream = nullptr;
    const DacAutoencoderOptions * decoder = nullptr;

    TensorValue snake(TensorValue x, const modules::Snake1dWeights & weights) const {
        const auto channels = x.shape.dims[1];
        x = core::ensure_backend_addressable_layout(ctx, x);
        if (weights.inverse_alpha) {
            const auto batch = x.shape.dims[0], time = x.shape.dims[2];
            if (batch == 1) return modules::Snake1dModule({channels}).build(ctx, x, weights);
            // Fold independent lanes into channels for the fused Snake kernel.
            auto flat = core::reshape_tensor(ctx, x, TensorShape::from_dims({1, batch * channels, time}));
            flat = modules::Snake1dModule({batch * channels}).build(ctx, flat, weights);
            return core::reshape_tensor(ctx, flat, x.shape);
        }
        const auto & alpha = weights.alpha;
        if (ctx.backend_type == core::BackendType::Cpu && ggml_is_contiguous(x.tensor))
            return core::wrap_tensor(
                ggml_map_custom2(ctx.ggml, x.tensor, alpha.tensor, snake_cpu, GGML_N_TASKS_MAX, nullptr), x.shape,
                GGML_TYPE_F32);
        // CUDA SnakeBeta multiplies by a rounded reciprocal. Direct division matters
        // here because small differences in prompt latents propagate through sampling.
        if (ctx.backend_type == core::BackendType::Cuda) {
            auto * a = core::reshape_tensor(ctx, alpha, TensorShape::from_dims({1, channels, 1})).tensor;
            auto * sine = ggml_sin(ctx.ggml, ggml_mul(ctx.ggml, x.tensor, a));
            auto * denom = ggml_scale_bias(ctx.ggml, a, 1.0F, 1.0e-9F);
            auto * periodic = ggml_div(ctx.ggml, ggml_mul(ctx.ggml, sine, sine), denom);
            return core::wrap_tensor(ggml_add(ctx.ggml, x.tensor, periodic), x.shape, GGML_TYPE_F32);
        }
        return modules::SnakeBeta1dModule({channels, false}).build(ctx, x, {alpha, alpha});
    }

    TensorValue conv(TensorValue x, const Conv1dWeights & w, int stride = 1, int dilation = 1,
                     bool depthwise = false) const {
        const auto in = x.shape.dims[1], out = w.weight.shape.dims[0], kernel = w.weight.shape.dims[2];
        const auto extent = (kernel - 1) * dilation + 1 - stride;
        int padding = 0;
        if (config.padding != DacPadding::Causal) {
            padding = static_cast<int>(extent / 2);
            if (!decoder && config.padding == DacPadding::SymmetricCrop)
                padding = static_cast<int>((extent + 1) / 2);
        } else if (extent > 0) {
            const auto left = extent + (config.round_encoder_padding_up ? extent % 2 : 0);
            if (stream) {
                x = stream->prepend_history(x, left);
            } else if (!depthwise) {
                return modules::CausalConv1dModule({in, out, kernel, stride, dilation, true,
                                                    modules::StreamingPadMode::Constant,
                                                    modules::StreamingConv1dPaddingMode::Explicit, left, 0})
                    .build(ctx, x, w);
            } else {
                auto prefix = modules::RepeatModule({TensorShape::from_dims({1, in, left})})
                                  .build(ctx, modules::SliceModule({2, 0, 1}).build(ctx, x));
                prefix = modules::ScaleBiasModule({0.0f, 0.0f}).build(ctx, prefix);
                x = modules::ConcatModule({2}).build(ctx, prefix, x);
            }
        }
        if (depthwise)
            return modules::DepthwiseConv1dModule({in, kernel, stride, padding, dilation, true})
                .build(ctx, x, {w.weight, w.bias});
        if (decoder && kernel == 1 && stride == 1 && decoder->pointwise_as_linear) {
            const modules::TransposeModule transpose({{0, 2, 1, 3}, 3});
            auto matrix = core::reshape_tensor(ctx, w.weight, TensorShape::from_dims({out, in}));
            auto y = modules::LinearModule({in, out, true}).build(ctx, transpose.build(ctx, x), {matrix, w.bias});
            return transpose.build(ctx, y);
        }
        if (decoder && decoder->decoder_conv == DacConvImpl::ImplicitGemm && stride == 1) {
            modules::Conv2dConfig cfg{in, out, 1, kernel};
            cfg.padding_width = padding;
            cfg.dilation_width = dilation;
            cfg.implicit_gemm = true;
            const modules::Conv2dModule conv2d(cfg);
            if (conv2d.uses_implicit_gemm(ctx.backend_type, x.type, w.weight.type)) {
                const auto batch = x.shape.dims[0], time = x.shape.dims[2];
                auto input = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
                                                  TensorShape::from_dims({batch, in, 1, time}));
                auto matrix = core::reshape_tensor(ctx, w.weight, TensorShape::from_dims({out, in, 1, kernel}));
                auto y = conv2d.build(ctx, input, {matrix, w.bias});
                return core::reshape_tensor(ctx, y, TensorShape::from_dims({batch, out, y.shape.dims[3]}));
            }
        }
        if (x.shape.dims[0] > 1) {
            auto y = modules::Conv1dModule({in, out, kernel, stride, padding, dilation, false})
                         .build(ctx, x, {w.weight, std::nullopt});
            auto bias = core::reshape_tensor(ctx, *w.bias, TensorShape::from_dims({1, out, 1}));
            return modules::AddModule(false, true).build(ctx, y, bias);
        }
        return modules::Conv1dModule({in, out, kernel, stride, padding, dilation, true}).build(ctx, x, w);
    }

    TensorValue residuals(TensorValue x, const Stage & stage) const {
        for (size_t i = 0; i < stage.units.size(); ++i) {
            const auto & r = stage.units[i];
            auto y = conv(snake(x, r.alpha1), r.dilated, 1, dilations[i], config.depthwise);
            y = conv(snake(y, r.alpha2), r.pointwise);
            x = modules::AddModule{}.build(ctx, x, y);
        }
        return x;
    }

    TensorValue decode(TensorValue x, const Weights & w) const {
        x = conv(x, w.decoder_in, 1, 1, config.depthwise);
        if (config.depthwise)
            x = conv(x, w.projection);
        for (const auto & stage : w.decoder) {
            if (stage.condition.scale.valid()) {
                x = modules::MulModule(true).build(ctx, x, stage.condition.scale);
                x = modules::AddModule(false, true).build(ctx, x, stage.condition.bias);
            }
            x = snake(x, stage.alpha);
            const auto frames = x.shape.dims[2] * stage.stride;
            const auto & dims = stage.up.weight.shape.dims;
            int64_t start = config.padding == DacPadding::Centered ? (dims[2] - stage.stride) / 2 : 0;
            if (stream) {
                const auto history = (dims[2] - 1) / stage.stride;
                x = stream->prepend_history(x, history);
                start = history * stage.stride;
            }
            modules::ConvTranspose1dConfig up{dims[0], dims[1], dims[2], stage.stride, 0, 1, true};
            if (config.padding == DacPadding::SymmetricCrop) {
                start = (stage.stride + 1) / 2;
                if (modules::is_conv_transpose1d_col2im_fast_path_eligible(ctx, up))
                    up.padding = static_cast<int>(start);
            }
            x = modules::ConvTranspose1dModule(up).build(ctx, x, stage.up);
            if (!up.padding) {
                const auto count = config.padding == DacPadding::SymmetricCrop ? x.shape.dims[2] - 2 * start : frames;
                x = modules::SliceModule({2, start, count}).build(ctx, x);
            }
            if (config.padding == DacPadding::Causal)
                x = core::wrap_tensor(ggml_cont(ctx.ggml, x.tensor), x.shape, x.type);
            x = residuals(x, stage);
        }
        return modules::TanhModule{}.build(ctx, conv(snake(x, w.final_alpha), w.output));
    }
};

int64_t stride_product(const std::vector<int64_t> & rates) {
    int64_t product = 1;
    for (auto rate : rates) {
        if (rate <= 0)
            throw std::invalid_argument("DAC rates must be positive");
        product *= rate;
    }
    return product;
}

} // namespace

struct DacAutoencoderRuntime::Impl {
    core::ExecutionContext & execution;
    DacAutoencoderConfig config;
    DacAutoencoderOptions options;
    int64_t encoder_stride, decoder_stride;
    int64_t encoder_overlap = 0, decoder_overlap = 0;
    core::BackendWeightStore store;
    Weights weights;
    std::unique_ptr<Graph> encoder, decoder, stream;

    Impl(const assets::TensorSource & source, core::ExecutionContext & execution, DacAutoencoderConfig cfg,
         DacAutoencoderOptions opts)
        : execution(execution), config(std::move(cfg)), options(std::move(opts)),
          encoder_stride(stride_product(config.encoder_rates)),
          decoder_stride(stride_product(config.decoder_rates)),
          store(execution.backend(), execution.backend_type(), options.trace_name + ".weights",
                options.weight_context_bytes) {
        if (options.tile_frames < 0)
            throw std::invalid_argument("vae_tile_frames must be non-negative");
        if (options.latent_frame_capacity < 0 || options.frame_alignment <= 0)
            throw std::invalid_argument("Invalid DAC frame capacity or alignment");
        if (config.decoder_batch <= 0)
            throw std::invalid_argument("DAC decoder batch must be positive");
        if (config.decoder_rates.empty() || config.decoder_dim <= 0 || config.latent_dim <= 0)
            throw std::invalid_argument("Invalid DAC decoder dimensions");
        if (!config.encoder_rates.empty() &&
            (options.encoder_sample_capacity <= 0 || options.encoder_sample_capacity % encoder_stride != 0))
            throw std::invalid_argument(
                "DAC encoder sample capacity must be a positive multiple of the encoder stride");
        if (options.encode_tile_frames < 0)
            throw std::invalid_argument("vae_encode_tile_frames must be non-negative");
        if (options.encode_tile_frames && (config.encoder_rates.empty() || config.padding != DacPadding::Causal))
            throw std::invalid_argument("Encoder tiling requires a causal DAC encoder");
        weights = bind_weights(store, source, config, options);
        const auto overlap = [](const char * name, int64_t tile, std::optional<int64_t> requested, int64_t minimum) {
            if (requested && !tile)
                throw std::invalid_argument(std::string(name) + " requires tiling to be enabled");
            if (requested && *requested < minimum)
                throw std::invalid_argument(std::string(name) + " must be at least " + std::to_string(minimum));
            return requested.value_or(minimum);
        };
        decoder_overlap = overlap("vae_tile_overlap_frames", options.tile_frames,
                                  options.tile_overlap_frames, decoder_context_frames());
        encoder_overlap = overlap("vae_encode_tile_overlap_frames", options.encode_tile_frames,
                                  options.encode_tile_overlap_frames, encoder_context_frames());
    }

    // Walk back from the 3-tap mean projection to the 7-tap input convolution.
    // A downsampling layer expands the required history into its input sample units.
    int64_t encoder_context_frames() const {
        int64_t history = 2;
        for (auto it = config.encoder_rates.rbegin(); it != config.encoder_rates.rend(); ++it) {
            history = history * *it + *it + (config.round_encoder_padding_up ? *it % 2 : 0);
            for (int dilation : dilations)
                history += 6 * dilation;
        }
        return (history + 6 + encoder_stride - 1) / encoder_stride;
    }

    // Walk the receptive field backwards, including the outer 7-tap convolutions.
    int64_t decoder_context_frames() const {
        const bool causal = config.padding == DacPadding::Causal;
        const int radius = causal ? 6 : 3;
        int64_t history = radius;
        for (auto it = weights.decoder.rbegin(); it != weights.decoder.rend(); ++it) {
            for (int dilation : dilations)
                history += radius * dilation;
            const auto extra = it->up.weight.shape.dims[2] - it->stride;
            const auto halo = causal ? extra : extra / 2;
            history = (history + halo + it->stride - 1) / it->stride;
        }
        return history + radius;
    }

    Graph & prepare_decoder(int64_t frames, bool incremental) {
        auto & slot = incremental ? stream : decoder;
        const bool reserve =
            !incremental && options.latent_frame_capacity > 0 && config.padding == DacPadding::Causal;
        const auto align = options.frame_alignment;
        int64_t capacity = frames;
        if (reserve) {
            capacity = std::max(align, options.latent_frame_capacity);
            while (capacity < frames)
                capacity *= 2;
        } else if (config.padding == DacPadding::Causal) {
            capacity = (frames + align - 1) / align * align;
        }
        const bool reuse = slot && (reserve ? slot->capacity >= frames : slot->capacity == capacity);
        const auto start = Clock::now();
        if (!reuse) {
            if (!slot || !slot->capacity)
                slot = std::make_unique<Graph>(
                    execution, options.trace_name + (incremental ? ".streaming_decoder" : ".decoder"),
                    options.graph_context_bytes);
            auto x = slot->begin(config.latent_dim, capacity);
            Builder builder{slot->plan.build_context(), config, incremental ? slot.get() : nullptr, &options};
            slot->finish(builder.decode(x, weights));
        }
        if (!incremental) {
            debug::timing_log_scalar(options.trace_name + ".decoder.graph.rebuilt", !reuse);
            debug::timing_log_scalar(options.trace_name + ".decoder.graph.reused", reuse);
            debug::timing_log_scalar(options.trace_name + ".decoder.graph.build_ms",
                                     reuse ? 0.0 : debug::elapsed_ms(start));
            debug::timing_log_scalar(options.trace_name + ".decoder.latent_capacity", slot->capacity);
        }
        return *slot;
    }

    runtime::AudioBuffer decode(const std::vector<float> & data, int64_t frames, DacLatentLayout layout,
                                bool incremental) {
        if (config.decoder_batch != 1)
            throw std::logic_error("Batched DAC decoding requires build_decoder");
        const auto channels = config.latent_dim;
        if (frames <= 0 || data.size() % channels || static_cast<int64_t>(data.size() / channels) != frames)
            throw std::invalid_argument("DAC latent shape mismatch");
        const bool tiled = !incremental && frames > options.tile_threshold_frames && options.tile_frames > 0;
        auto tile = tiled ? std::min(frames, options.tile_frames) : frames;
        const auto halo = tile < frames ? std::min(decoder_overlap, frames) : 0;
        const bool centered = config.padding != DacPadding::Causal;
        const auto window = std::min(frames, tile + (centered ? 2 : 1) * halo);
        if (window == frames)
            tile = frames;
        runtime::AudioBuffer audio{config.output_sample_rate, 1, {}};
        std::vector<float> planar;
        auto * active = &prepare_decoder(window, incremental);
        // Odd strides with symmetric cropping shorten only the final tile.
        const bool crop = config.padding == DacPadding::SymmetricCrop;
        const auto tail = crop ? window * decoder_stride - active->output->ne[0] : 0;
        audio.samples.resize(frames * decoder_stride - tail);
        for (int64_t first = 0; first < frames; first += tile) {
            const auto end = std::min(first + tile, frames);
            // Reuse the full graph for interior tiles. A cropped final tile only
            // needs its left context. Drop the full workspace before downsizing.
            const auto width = crop && end == frames ? std::min(window, frames - first + halo) : window;
            if (width < window) {
                decoder.reset();
                active = &prepare_decoder(width, false);
            }
            auto & graph = *active;
            const auto left = std::clamp<int64_t>(first - halo, 0, frames - width);
            const auto right = left + width;
            if (layout == DacLatentLayout::ChannelMajor && window == frames && graph.capacity == frames) {
                graph.compute(data.data());
            } else {
                planar.assign(channels * graph.capacity, 0.f);
                for (int64_t c = 0; c < channels; ++c) {
                    float * dst = planar.data() + c * graph.capacity;
                    if (layout == DacLatentLayout::ChannelMajor)
                        std::copy_n(data.data() + c * frames + left, right - left, dst);
                    else
                        for (int64_t t = left; t < right; ++t)
                            dst[t - left] = data[t * channels + c];
                }
                graph.compute(planar.data());
            }
            ggml_backend_tensor_get(graph.output, audio.samples.data() + first * decoder_stride,
                                    (first - left) * decoder_stride * sizeof(float),
                                    ((end - first) * decoder_stride - (end == frames ? tail : 0)) * sizeof(float));
        }
        return audio;
    }
};

DacAutoencoderRuntime::DacAutoencoderRuntime(const assets::TensorSource & source,
                                             core::ExecutionContext & execution, DacAutoencoderConfig config,
                                             DacAutoencoderOptions options)
    : impl_(std::make_unique<Impl>(source, execution, std::move(config), std::move(options))) {}
DacAutoencoderRuntime::~DacAutoencoderRuntime() = default;

std::vector<float> DacAutoencoderRuntime::encode(const std::vector<float> & mono, bool pad_left) {
    auto & p = *impl_;
    const auto & w = p.weights;
    if (w.encoder.empty())
        throw std::logic_error("DAC encoder is not configured");
    const auto limit = p.options.encoder_sample_capacity / p.encoder_stride;
    const auto tile = p.options.encode_tile_frames ? std::min(limit, p.options.encode_tile_frames) : limit;
    const auto window = tile + std::min(limit - tile, p.encoder_overlap);
    const auto alignment = p.options.frame_alignment * p.encoder_stride;
    const auto samples = static_cast<int64_t>(mono.size());
    const auto padded = (samples + alignment - 1) / alignment * alignment;
    if (padded > p.options.encoder_sample_capacity)
        throw std::invalid_argument("DAC encoder sample capacity exceeded");
    auto capacity = window * p.encoder_stride;
    if (p.config.padding != DacPadding::Causal) {
        // Centered filters see the right edge. Extra zero frames change the reference codes.
        capacity = padded;
        if (p.encoder && p.encoder->capacity != capacity) p.encoder.reset();
    }
    if (!p.encoder) {
        auto graph = std::make_unique<Graph>(p.execution, p.options.trace_name + ".encoder",
                                             p.options.encoder_graph_context_bytes);
        auto x = graph->begin(1, capacity);
        Builder builder{graph->plan.build_context(), p.config};
        x = builder.conv(x, w.encoder_in);
        for (const auto & stage : w.encoder) {
            x = builder.residuals(x, stage);
            x = builder.conv(builder.snake(x, stage.alpha), stage.down, stage.stride);
        }
        if (p.config.encoder_final_snake) x = builder.snake(x, w.encoder_alpha);
        graph->finish(builder.conv(x, w.mean));
        p.encoder = std::move(graph);
    }
    const auto frames = padded / p.encoder_stride;
    const auto channels = p.config.latent_dim;
    const auto offset = pad_left ? padded - samples : 0;
    auto * output = p.encoder->output;
    std::vector<float> input(capacity), planar(ggml_nelements(output)), result(frames * channels);
    // Align the utterance once. Each window begins on the original stride grid.
    for (int64_t first = 0; first < frames;) {
        const auto left = std::clamp<int64_t>(first - p.encoder_overlap, 0, std::max<int64_t>(0, frames - window));
        const auto end = window >= frames ? frames : std::min(frames, first + tile);
        const auto start = left * p.encoder_stride - offset;
        const auto begin = std::max<int64_t>(0, start);
        const auto stop = std::min(samples, start + capacity);
        if (first) std::fill(input.begin(), input.end(), 0.f);
        std::copy(mono.begin() + begin, mono.begin() + stop, input.begin() + (begin - start));
        p.encoder->compute(input.data());
        ggml_backend_tensor_get(output, planar.data(), 0, ggml_nbytes(output));
        for (int64_t t = first; t < end; ++t)
            for (int64_t c = 0; c < channels; ++c)
                result[t * channels + c] = planar[c * output->ne[0] + t - left];
        first = end;
    }
    return result;
}

runtime::AudioBuffer DacAutoencoderRuntime::decode(const std::vector<float> & latents, int64_t frames,
                                                   DacLatentLayout layout) {
    return impl_->decode(latents, frames, layout, false);
}
core::TensorValue DacAutoencoderRuntime::build_decoder(core::ModuleBuildContext & ctx, TensorValue latents) const {
    const auto & p = *impl_;
    core::validate_rank_between(latents, 3, 3, "DAC latents");
    core::validate_shape(latents, TensorShape::from_dims({p.config.decoder_batch, p.config.latent_dim,
                                                         latents.shape.dims[2]}), "DAC latents");
    return Builder{ctx, p.config, nullptr, &p.options}.decode(latents, p.weights);
}

void DacAutoencoderRuntime::reset_stream() {
    if (impl_->stream)
        impl_->stream->plan.clear_persistent();
}
runtime::AudioBuffer DacAutoencoderRuntime::decode_step(const std::vector<float> & latents) {
    if (impl_->config.padding != DacPadding::Causal)
        throw std::logic_error("Incremental DAC requires causal padding");
    return impl_->decode(latents, impl_->options.frame_alignment, DacLatentLayout::FrameMajor, true);
}
size_t DacAutoencoderRuntime::cached_graph_count() const {
    return static_cast<bool>(impl_->encoder) + static_cast<bool>(impl_->decoder) +
           static_cast<bool>(impl_->stream);
}
void DacAutoencoderRuntime::release_encoder_graph() {
    impl_->encoder.reset();
}
void DacAutoencoderRuntime::release_runtime_graphs() {
    impl_->encoder.reset();
    impl_->decoder.reset();
    impl_->stream.reset();
}
} // namespace engine::codecs
