#include "engine/framework/codecs/oobleck_audio_vae_runtime.h"
#include "engine/framework/modules/weight_binding.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::codecs {
namespace {
namespace binding = modules::binding;

using Clock = std::chrono::steady_clock;
constexpr int64_t kResidualDilations[]{1, 3, 9};

struct OobleckResidualUnitWeights {
    modules::SnakeBeta1dWeights snake_0;
    modules::Conv1dWeights conv_1;
    modules::SnakeBeta1dWeights snake_2;
    modules::Conv1dWeights conv_3;
};

struct OobleckDecoderBlockWeights {
    modules::SnakeBeta1dWeights snake_0;
    modules::ConvTranspose1dWeights upsample;
    std::vector<OobleckResidualUnitWeights> residuals;
};

struct OobleckEncoderBlockWeights {
    OobleckResidualUnitWeights residual_0;
    OobleckResidualUnitWeights residual_1;
    OobleckResidualUnitWeights residual_2;
    modules::SnakeBeta1dWeights snake_3;
    modules::Conv1dWeights downsample;
};

struct OobleckAudioVaeWeights {
    std::shared_ptr<core::BackendWeightStore> store;
    modules::Conv1dWeights encoder_in_conv;
    std::vector<OobleckEncoderBlockWeights> encoder_blocks;
    modules::SnakeBeta1dWeights encoder_final_snake;
    modules::Conv1dWeights encoder_out_conv;
    modules::Conv1dWeights decoder_in_conv;
    std::vector<OobleckResidualUnitWeights> decoder_pre_units;
    std::vector<OobleckDecoderBlockWeights> decoder_blocks;
    modules::SnakeBeta1dWeights decoder_final_snake;
    modules::Conv1dWeights decoder_out_conv;
};

std::vector<int64_t> channel_plan(const OobleckAudioVaeConfig & config) {
    if (config.c_mults.empty()) {
        throw std::runtime_error("Oobleck audio VAE c_mults must not be empty");
    }
    std::vector<int64_t> channels;
    channels.reserve(config.c_mults.size() + 1);
    channels.push_back(1);
    channels.insert(channels.end(), config.c_mults.begin(), config.c_mults.end());
    for (int64_t & value : channels) {
        value *= config.channels;
    }
    return channels;
}

void validate_config(const OobleckAudioVaeConfig & config) {
    if (config.decoder_input_kernel <= 0 || config.decoder_input_stride <= 0 || config.decoder_input_padding < 0) {
        throw std::runtime_error("Invalid Oobleck decoder input convolution");
    }
    if (config.decoder_pre_units < 0 || config.decoder_extra_units < 0) {
        throw std::runtime_error("Oobleck audio VAE decoder unit counts must be nonnegative");
    }
    if (config.sample_rate <= 0 || config.audio_channels <= 0 || config.channels <= 0 ||
        config.encoder_latent_dim <= 0 || config.decoder_latent_dim <= 0) {
        throw std::runtime_error("Oobleck audio VAE config dimensions must be positive");
    }
    if (config.c_mults.empty() || config.c_mults.size() != config.strides.size()) {
        throw std::runtime_error("Oobleck audio VAE c_mults and strides must have matching positive sizes");
    }
    if (config.resampling_shortcuts) {
        const auto channels = channel_plan(config);
        for (size_t i = 0; i < config.strides.size(); ++i) {
            if (channels[i + 1] <= 0 || config.strides[i] % 2 != 0 ||
                channels[i] * config.strides[i] % channels[i + 1] != 0)
                throw std::invalid_argument("Oobleck resampling shortcut requires even strides and exact channel groups");
        }
        if (channels.back() % config.encoder_latent_dim || channels.back() % config.decoder_latent_dim ||
            config.decoder_input_stride != 1 || 2 * config.decoder_input_padding + 1 != config.decoder_input_kernel)
            throw std::invalid_argument("Oobleck shortcut projections require matching lengths and exact channel groups");
    }
    if (!config.decoder_output_padding.empty()) {
        if (config.decoder_output_padding.size() != config.strides.size()) {
            throw std::runtime_error("Oobleck audio VAE decoder_output_padding must match strides");
        }
        for (size_t i = 0; i < config.strides.size(); ++i) {
            if (config.decoder_output_padding[i] < 0 || config.decoder_output_padding[i] >= config.strides[i]) {
                throw std::runtime_error("Oobleck audio VAE decoder output padding must be smaller than stride");
            }
        }
    }
    if (!config.use_snake) {
        throw std::runtime_error("Oobleck audio VAE framework runtime currently supports SnakeBeta checkpoints");
    }
    for (const int64_t stride : config.strides) {
        if (stride <= 0) {
            throw std::runtime_error("Oobleck audio VAE strides must be positive");
        }
    }
}

std::string join_name(const std::string & prefix, const std::string & name) {
    return prefix.empty() ? name : prefix + "." + name;
}

// Clamp the squared norm before rounding to float and taking the square root.
constexpr binding::WeightNormOptions kWeightNorm{
    binding::WeightNormScale::FloatSquaredNorm, 1.0e-24, false, true, /*fold_in_place=*/true};

modules::SnakeBeta1dWeights load_snake(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const std::string & prefix,
    int64_t channels) {
    return {
        store.load_f32_tensor(source, prefix + ".alpha", {channels}),
        store.load_f32_tensor(source, prefix + ".beta", {channels}),
    };
}

OobleckResidualUnitWeights load_residual_unit(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const std::string & prefix,
    assets::TensorStorageType storage_type,
    int64_t channels) {
    return {
        load_snake(store, source, prefix + ".layers.0", channels),
        binding::conv1d_from_source_resolving_weight_norm(
            store, source, prefix + ".layers.1", storage_type, channels, channels, 7, true, kWeightNorm),
        load_snake(store, source, prefix + ".layers.2", channels),
        binding::conv1d_from_source_resolving_weight_norm(
            store, source, prefix + ".layers.3", storage_type, channels, channels, 1, true, kWeightNorm),
    };
}

OobleckEncoderBlockWeights load_encoder_block(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const std::string & prefix,
    assets::TensorStorageType storage_type,
    int64_t in_channels,
    int64_t out_channels,
    int64_t stride) {
    return {
        load_residual_unit(store, source, prefix + ".layers.0", storage_type, in_channels),
        load_residual_unit(store, source, prefix + ".layers.1", storage_type, in_channels),
        load_residual_unit(store, source, prefix + ".layers.2", storage_type, in_channels),
        load_snake(store, source, prefix + ".layers.3", in_channels),
        binding::conv1d_from_source_resolving_weight_norm(
            store, source, prefix + ".layers.4", storage_type, out_channels, in_channels, 2 * stride, true, kWeightNorm),
    };
}

OobleckDecoderBlockWeights load_decoder_block(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const std::string & prefix,
    assets::TensorStorageType storage_type,
    int64_t in_channels,
    int64_t out_channels,
    int64_t stride,
    int64_t extra_units) {
    OobleckDecoderBlockWeights weights{
        load_snake(store, source, prefix + ".layers.0", in_channels),
        binding::conv_transpose1d_from_source_resolving_weight_norm(
            store, source, prefix + ".layers.1", storage_type, in_channels, out_channels, 2 * stride, true, kWeightNorm),
        {},
    };
    for (int64_t i = 0; i < 3 + extra_units; ++i) {
        weights.residuals.push_back(load_residual_unit(
            store, source, prefix + ".layers." + std::to_string(i + 2), storage_type, out_channels));
    }
    if (source.has_tensor(prefix + ".layers." + std::to_string(5 + extra_units) + ".layers.0.alpha")) {
        throw std::runtime_error("Oobleck audio VAE decoder_extra_units does not match checkpoint: " + prefix);
    }
    return weights;
}

OobleckAudioVaeWeights load_weights(
    const assets::TensorSource & source,
    const OobleckAudioVaeConfig & config,
    ggml_backend_t backend,
    core::BackendType backend_type,
    const OobleckAudioVaeRuntimeOptions & options) {
    const auto total_start = Clock::now();
    const auto channels = channel_plan(config);
    OobleckAudioVaeWeights weights;
    weights.store = std::make_shared<core::BackendWeightStore>(
        backend,
        backend_type,
        "framework.oobleck_audio_vae.weights",
        options.weight_context_bytes);
    const auto bind_start = Clock::now();
    weights.encoder_in_conv = binding::conv1d_from_source_resolving_weight_norm(
        *weights.store,
        source,
        join_name(config.encoder_prefix, "layers.0"),
        options.weight_storage_type,
        channels.front(),
        config.audio_channels,
        7,
        true, kWeightNorm);
    weights.encoder_blocks.reserve(config.strides.size());
    for (size_t i = 0; i < config.strides.size(); ++i) {
        weights.encoder_blocks.push_back(load_encoder_block(
            *weights.store,
            source,
            join_name(config.encoder_prefix, "layers." + std::to_string(i + 1)),
            options.weight_storage_type,
            channels[i],
            channels[i + 1],
            config.strides[i]));
    }
    if (config.resampling_shortcuts) {
        weights.encoder_out_conv = binding::conv1d_from_source_resolving_weight_norm(
            *weights.store, source, join_name(config.encoder_prefix, "layers." + std::to_string(config.strides.size() + 1)),
            options.weight_storage_type, config.encoder_latent_dim, channels.back(), 3, true, kWeightNorm);
    } else {
        weights.encoder_final_snake = load_snake(
            *weights.store,
            source,
            join_name(config.encoder_prefix, "layers." + std::to_string(config.strides.size() + 1)),
            channels.back());
        weights.encoder_out_conv = binding::conv1d_from_source_resolving_weight_norm(
            *weights.store,
            source,
            join_name(config.encoder_prefix, "layers." + std::to_string(config.strides.size() + 2)),
            options.weight_storage_type,
            config.encoder_latent_dim,
            channels.back(),
            3,
            true, kWeightNorm);
    }
    weights.decoder_in_conv = binding::conv1d_from_source_resolving_weight_norm(
        *weights.store,
        source,
        join_name(config.decoder_prefix, "layers.0"),
        options.weight_storage_type,
        channels.back(),
        config.decoder_latent_dim,
        config.decoder_input_kernel,
        true, kWeightNorm);
    for (int64_t i = 0; i < config.decoder_pre_units; ++i) {
        weights.decoder_pre_units.push_back(load_residual_unit(
            *weights.store, source, join_name(config.decoder_prefix, "pre." + std::to_string(i)),
            options.weight_storage_type, channels.back()));
    }
    if (source.has_tensor(join_name(config.decoder_prefix,
            "pre." + std::to_string(config.decoder_pre_units) + ".layers.0.alpha"))) {
        throw std::runtime_error("Oobleck audio VAE decoder_pre_units does not match checkpoint");
    }
    weights.decoder_blocks.reserve(config.strides.size());
    for (int64_t block = static_cast<int64_t>(config.strides.size()); block > 0; --block) {
        const int64_t layer_index = static_cast<int64_t>(config.strides.size()) - block + 1;
        weights.decoder_blocks.push_back(load_decoder_block(
            *weights.store,
            source,
            join_name(config.decoder_prefix, "layers." + std::to_string(layer_index)),
            options.weight_storage_type,
            channels[static_cast<size_t>(block)],
            channels[static_cast<size_t>(block - 1)],
            config.strides[static_cast<size_t>(block - 1)],
            config.decoder_extra_units));
    }
    weights.decoder_final_snake = load_snake(
        *weights.store,
        source,
        join_name(config.decoder_prefix, "layers." + std::to_string(config.strides.size() + 1)),
        channels.front());
    weights.decoder_out_conv = binding::conv1d_from_source_resolving_weight_norm(
        *weights.store,
        source,
        join_name(config.decoder_prefix, "layers." + std::to_string(config.strides.size() + 2)),
        options.weight_storage_type,
        config.audio_channels,
        channels.front(),
        7,
        false, kWeightNorm);
    engine::debug::timing_log_scalar("framework.oobleck_audio_vae.weights_bind_ms", engine::debug::elapsed_ms(bind_start));
    const auto upload_start = Clock::now();
    weights.store->upload();
    engine::debug::timing_log_scalar("framework.oobleck_audio_vae.weights_upload_ms", engine::debug::elapsed_ms(upload_start));
    engine::debug::timing_log_scalar("framework.oobleck_audio_vae.weights_total_ms", engine::debug::elapsed_ms(total_start));
    return weights;
}

core::TensorValue snake_beta(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const modules::SnakeBeta1dWeights & weights,
    int64_t channels,
    bool logscale) {
    return modules::SnakeBeta1dModule({channels, logscale}).build(ctx, input, weights);
}

core::TensorValue residual_unit(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const OobleckResidualUnitWeights & weights,
    int64_t channels,
    int64_t dilation,
    bool logscale) {
    auto hidden = snake_beta(ctx, input, weights.snake_0, channels, logscale);
    hidden = modules::Conv1dModule({channels, channels, 7, 1, static_cast<int>(dilation * 3), static_cast<int>(dilation), true})
                 .build(ctx, hidden, weights.conv_1);
    hidden = snake_beta(ctx, hidden, weights.snake_2, channels, logscale);
    hidden = modules::Conv1dModule({channels, channels, 1, 1, 0, 1, true}).build(ctx, hidden, weights.conv_3);
    return modules::AddModule{}.build(ctx, input, hidden);
}

core::TensorValue averaging_shortcut(core::ModuleBuildContext & ctx, core::TensorValue x, int64_t out, int64_t factor) {
    const auto batch = x.shape.dims[0], n = x.shape.dims[2] / factor, c = x.shape.dims[1];
    x = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
                             core::TensorShape::from_dims({batch, c, n, factor}));
    x = modules::TransposeModule({{0, 1, 3, 2}, 4}).build(ctx, x);
    x = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
                             core::TensorShape::from_dims({batch, out, c * factor / out, n}));
    x = modules::ReduceMeanModule({2}).build(ctx, x);
    return core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
                                core::TensorShape::from_dims({batch, out, n}));
}

core::TensorValue duplicating_shortcut(core::ModuleBuildContext & ctx, core::TensorValue x, int64_t out, int64_t factor) {
    const auto batch = x.shape.dims[0], n = x.shape.dims[2], c = x.shape.dims[1], repeat = out * factor / c;
    x = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
                             core::TensorShape::from_dims({batch, c, 1, n}));
    x = modules::RepeatModule({core::TensorShape::from_dims({batch, c, repeat, n})}).build(ctx, x);
    x = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
                             core::TensorShape::from_dims({batch, out, factor, n}));
    x = modules::TransposeModule({{0, 1, 3, 2}, 4}).build(ctx, x);
    return core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
                                core::TensorShape::from_dims({batch, out, n * factor}));
}

core::TensorValue encoder_block(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const OobleckEncoderBlockWeights & weights,
    int64_t in_channels,
    int64_t out_channels,
    int64_t stride,
    bool logscale) {
    auto hidden = residual_unit(ctx, input, weights.residual_0, in_channels, 1, logscale);
    hidden = residual_unit(ctx, hidden, weights.residual_1, in_channels, 3, logscale);
    hidden = residual_unit(ctx, hidden, weights.residual_2, in_channels, 9, logscale);
    hidden = snake_beta(ctx, hidden, weights.snake_3, in_channels, logscale);
    return modules::Conv1dModule({
        in_channels,
        out_channels,
        2 * stride,
        static_cast<int>(stride),
        static_cast<int>(std::ceil(static_cast<float>(stride) / 2.0F)),
        1,
        true})
        .build(ctx, hidden, weights.downsample);
}

core::TensorValue decoder_block(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const OobleckDecoderBlockWeights & weights,
    int64_t in_channels,
    int64_t out_channels,
    int64_t stride,
    int64_t output_padding,
    bool logscale) {
    auto hidden = snake_beta(ctx, input, weights.snake_0, in_channels, logscale);
    hidden = modules::ConvTranspose1dModule({
        in_channels,
        out_channels,
        2 * stride,
        static_cast<int>(stride),
        0,
        1,
        true})
        .build(ctx, hidden, weights.upsample);
    hidden = modules::SliceModule({
        2,
        static_cast<int64_t>(std::ceil(static_cast<float>(stride) / 2.0F)),
        input.shape.dims[2] * stride + stride - 2 * static_cast<int64_t>(std::ceil(static_cast<float>(stride) / 2.0F)) + output_padding})
        .build(ctx, hidden);
    for (size_t i = 0; i < weights.residuals.size(); ++i) {
        hidden = residual_unit(ctx, hidden, weights.residuals[i], out_channels, kResidualDilations[i % 3], logscale);
    }
    return hidden;
}

}  // namespace

struct OobleckAudioVaeRuntime::Impl {
    class EncodeGraph;
    class DecodeGraph;

    Impl(
        std::shared_ptr<const assets::TensorSource> source,
        core::ExecutionContext & execution,
        OobleckAudioVaeConfig config,
        OobleckAudioVaeRuntimeOptions options)
        : source(std::move(source)),
          execution(&execution),
          config(std::move(config)),
          options(options) {
        if (!this->source) {
            throw std::runtime_error("Oobleck audio VAE runtime requires tensor source");
        }
        validate_config(this->config);
        if (options.preload_weights) require_weights();
    }

    const OobleckAudioVaeWeights & require_weights() {
        if (!weights) {
            const auto start = Clock::now();
            weights = std::make_unique<OobleckAudioVaeWeights>(load_weights(
                *source,
                config,
                execution->backend(),
                execution->backend_type(),
                options));
            source->release_storage();
            engine::debug::timing_log_scalar("framework.oobleck_audio_vae.require_weights_ms", engine::debug::elapsed_ms(start));
        }
        return *weights;
    }

    std::shared_ptr<const assets::TensorSource> source;
    core::ExecutionContext * execution = nullptr;
    OobleckAudioVaeConfig config;
    OobleckAudioVaeRuntimeOptions options;
    std::unique_ptr<OobleckAudioVaeWeights> weights;
    std::unique_ptr<EncodeGraph> encode_graph;
    std::unique_ptr<DecodeGraph> decode_graph;
};

class OobleckAudioVaeRuntime::Impl::EncodeGraph {
public:
    EncodeGraph(core::ExecutionContext & execution, const OobleckAudioVaeConfig & config, const OobleckAudioVaeRuntimeOptions & options, const OobleckAudioVaeWeights & weights, int64_t frames)
        : backend_(execution.backend()),
          threads_(std::max(1, execution.config().threads)),
          config_(config),
          weights_(weights),
          frames_(frames),
          graph_(execution, {"framework.oobleck_audio_vae.encode", options.graph_arena_bytes, options.graph_nodes, 0}) {
        if (backend_ == nullptr || frames_ <= 0) {
            throw std::runtime_error("Oobleck audio VAE encode graph initialization failed");
        }
        build();
    }

    bool matches(int64_t frames) const noexcept {
        return frames == frames_;
    }

    void prepare() {
        if (!graph_.allocated()) graph_.allocate_releasable();
    }

    void release_buffers() {
        if (graph_.allocated()) graph_.release_buffers();
    }

    std::vector<float> run(const std::vector<float> & planar_audio) {
        if (static_cast<int64_t>(planar_audio.size()) != config_.audio_channels * frames_) {
            throw std::runtime_error("Oobleck audio VAE encode input shape mismatch");
        }
        const auto total_start = Clock::now();
        const auto upload_start = Clock::now();
        core::write_tensor_f32(input_, planar_audio);
        engine::debug::timing_log_scalar("framework.oobleck_audio_vae.encode.input_upload_ms", engine::debug::elapsed_ms(upload_start));
        core::set_backend_threads(backend_, threads_);
        const auto compute_start = Clock::now();
        graph_.compute();
        engine::debug::timing_log_scalar("framework.oobleck_audio_vae.encode.graph_compute_ms", engine::debug::elapsed_ms(compute_start));
        const auto read_start = Clock::now();
        auto out = core::read_tensor_f32(output_);
        engine::debug::timing_log_scalar("framework.oobleck_audio_vae.encode.output_read_ms", engine::debug::elapsed_ms(read_start));
        engine::debug::timing_log_scalar("framework.oobleck_audio_vae.encode.total_ms", engine::debug::elapsed_ms(total_start));
        return out;
    }

private:
    void build() {
        const auto start = Clock::now();
        auto & ctx = graph_.build_context();
        input_ = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, config_.audio_channels, frames_}));
        ggml_set_input(input_.tensor);
        auto output = build_graph_output(ctx);
        output_ = output.tensor;
        ggml_set_output(output_);
        ggml_build_forward_expand(graph_.graph(), output_);
        engine::debug::timing_log_scalar("framework.oobleck_audio_vae.encode.graph_frames", frames_);
        engine::debug::timing_log_scalar("framework.oobleck_audio_vae.encode.graph_build_ms", engine::debug::elapsed_ms(start));
    }

    core::TensorValue build_graph_output(core::ModuleBuildContext & ctx) const {
        const auto channels = channel_plan(config_);
        auto hidden = modules::Conv1dModule({config_.audio_channels, channels.front(), 7, 1, 3, 1, true})
                          .build(ctx, input_, weights_.encoder_in_conv);
        for (size_t i = 0; i < weights_.encoder_blocks.size(); ++i) {
            core::TensorValue shortcut;
            if (config_.resampling_shortcuts)
                shortcut = averaging_shortcut(ctx, hidden, channels[i + 1], config_.strides[i]);
            hidden = encoder_block(ctx, hidden, weights_.encoder_blocks[i], channels[i], channels[i + 1], config_.strides[i], config_.snake_logscale);
            if (config_.resampling_shortcuts) hidden = modules::AddModule().build(ctx, hidden, shortcut);
        }
        if (config_.resampling_shortcuts) {
            auto shortcut = averaging_shortcut(ctx, hidden, config_.encoder_latent_dim, 1);
            hidden = modules::Conv1dModule({channels.back(), config_.encoder_latent_dim, 3, 1, 1, 1, true})
                         .build(ctx, hidden, weights_.encoder_out_conv);
            return modules::AddModule().build(ctx, hidden, shortcut);
        }
        hidden = snake_beta(ctx, hidden, weights_.encoder_final_snake, channels.back(), config_.snake_logscale);
        return modules::Conv1dModule({channels.back(), config_.encoder_latent_dim, 3, 1, 1, 1, true})
            .build(ctx, hidden, weights_.encoder_out_conv);
    }

    ggml_backend_t backend_ = nullptr;
    int threads_ = 1;
    OobleckAudioVaeConfig config_;
    const OobleckAudioVaeWeights & weights_;
    int64_t frames_ = 0;
    core::PreparedGraph graph_;
    core::TensorValue input_;
    ggml_tensor * output_ = nullptr;
};

class OobleckAudioVaeRuntime::Impl::DecodeGraph {
public:
    DecodeGraph(core::ExecutionContext & execution, const OobleckAudioVaeConfig & config, const OobleckAudioVaeRuntimeOptions & options, const OobleckAudioVaeWeights & weights, int64_t batch, int64_t latent_frames)
        : backend_(execution.backend()),
          threads_(std::max(1, execution.config().threads)),
          config_(config),
          weights_(weights),
          batch_(batch),
          latent_frames_(latent_frames),
          graph_(execution, {"framework.oobleck_audio_vae.decode", options.graph_arena_bytes, options.graph_nodes, 0}) {
        if (backend_ == nullptr || batch_ <= 0 || latent_frames_ <= 0) {
            throw std::runtime_error("Oobleck audio VAE decode graph initialization failed");
        }
        build();
    }

    bool matches(int64_t batch, int64_t latent_frames) const noexcept {
        return batch == batch_ && latent_frames == latent_frames_;
    }

    void prepare() {
        if (!graph_.allocated()) graph_.allocate_releasable();
    }

    void release_buffers() {
        if (graph_.allocated()) graph_.release_buffers();
    }

    std::vector<float> run(const std::vector<float> & latents) {
        if (static_cast<int64_t>(latents.size()) != batch_ * config_.decoder_latent_dim * latent_frames_) {
            throw std::runtime_error("Oobleck audio VAE latent shape mismatch");
        }
        const auto total_start = Clock::now();
        const auto upload_start = Clock::now();
        core::write_tensor_f32(input_, latents);
        engine::debug::timing_log_scalar("framework.oobleck_audio_vae.decode.input_upload_ms", engine::debug::elapsed_ms(upload_start));
        core::set_backend_threads(backend_, threads_);
        const auto compute_start = Clock::now();
        graph_.compute();
        engine::debug::timing_log_scalar("framework.oobleck_audio_vae.decode.graph_compute_ms", engine::debug::elapsed_ms(compute_start));
        const auto read_start = Clock::now();
        auto out = core::read_tensor_f32(output_);
        engine::debug::timing_log_scalar("framework.oobleck_audio_vae.decode.output_read_ms", engine::debug::elapsed_ms(read_start));
        engine::debug::timing_log_scalar("framework.oobleck_audio_vae.decode.total_ms", engine::debug::elapsed_ms(total_start));
        return out;
    }

private:
    void build() {
        const auto start = Clock::now();
        auto & ctx = graph_.build_context();
        input_ = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({batch_, config_.decoder_latent_dim, latent_frames_}));
        ggml_set_input(input_.tensor);
        auto output = build_graph_output(ctx);
        output_ = output.tensor;
        output_frames_ = output.shape.dims[2];
        ggml_set_output(output_);
        ggml_build_forward_expand(graph_.graph(), output_);
        engine::debug::timing_log_scalar("framework.oobleck_audio_vae.decode.graph_batch", batch_);
        engine::debug::timing_log_scalar("framework.oobleck_audio_vae.decode.graph_latent_frames", latent_frames_);
        engine::debug::timing_log_scalar("framework.oobleck_audio_vae.decode.graph_output_frames", output_frames_);
        engine::debug::timing_log_scalar("framework.oobleck_audio_vae.decode.graph_build_ms", engine::debug::elapsed_ms(start));
    }

    core::TensorValue build_graph_output(core::ModuleBuildContext & ctx) const {
        const auto channels = channel_plan(config_);
        auto input = input_;
        if (config_.decoder_input_scale != 1.0F)
            input = modules::ScaleBiasModule({config_.decoder_input_scale, 0}).build(ctx, input);
        core::TensorValue shortcut;
        if (config_.resampling_shortcuts) shortcut = duplicating_shortcut(ctx, input, channels.back(), 1);
        auto hidden = modules::Conv1dModule({config_.decoder_latent_dim, channels.back(), config_.decoder_input_kernel,
            config_.decoder_input_stride, config_.decoder_input_padding, 1, true})
                          .build(ctx, input, weights_.decoder_in_conv);
        if (config_.resampling_shortcuts) hidden = modules::AddModule().build(ctx, hidden, shortcut);
        for (size_t i = 0; i < weights_.decoder_pre_units.size(); ++i) {
            hidden = residual_unit(ctx, hidden, weights_.decoder_pre_units[i], channels.back(),
                kResidualDilations[i % 3], config_.snake_logscale);
        }
        for (size_t i = 0; i < weights_.decoder_blocks.size(); ++i) {
            const int64_t block = static_cast<int64_t>(config_.strides.size() - i);
            if (config_.resampling_shortcuts)
                shortcut = duplicating_shortcut(ctx, hidden, channels[block - 1], config_.strides[block - 1]);
            hidden = decoder_block(
                ctx,
                hidden,
                weights_.decoder_blocks[i],
                channels[static_cast<size_t>(block)],
                channels[static_cast<size_t>(block - 1)],
                config_.strides[static_cast<size_t>(block - 1)],
                config_.decoder_output_padding.empty() ? 0 : config_.decoder_output_padding[static_cast<size_t>(block - 1)],
                config_.snake_logscale);
            if (config_.resampling_shortcuts) hidden = modules::AddModule().build(ctx, hidden, shortcut);
        }
        hidden = snake_beta(ctx, hidden, weights_.decoder_final_snake, channels.front(), config_.snake_logscale);
        auto output = modules::Conv1dModule({channels.front(), config_.audio_channels, 7, 1, 3, 1, false})
                          .build(ctx, hidden, weights_.decoder_out_conv);
        if (config_.final_tanh) {
            output = modules::TanhModule{}.build(ctx, output);
        }
        return output;
    }

    ggml_backend_t backend_ = nullptr;
    int threads_ = 1;
    OobleckAudioVaeConfig config_;
    const OobleckAudioVaeWeights & weights_;
    int64_t batch_ = 0;
    int64_t latent_frames_ = 0;
    int64_t output_frames_ = 0;
    core::PreparedGraph graph_;
    core::TensorValue input_;
    ggml_tensor * output_ = nullptr;
};

OobleckAudioVaeRuntime::OobleckAudioVaeRuntime(
    std::shared_ptr<const assets::TensorSource> source,
    core::ExecutionContext & execution,
    OobleckAudioVaeConfig config,
    OobleckAudioVaeRuntimeOptions options)
    : impl_(std::make_unique<Impl>(std::move(source), execution, std::move(config), options)) {}

OobleckAudioVaeRuntime::~OobleckAudioVaeRuntime() = default;
OobleckAudioVaeRuntime::OobleckAudioVaeRuntime(OobleckAudioVaeRuntime &&) noexcept = default;
OobleckAudioVaeRuntime & OobleckAudioVaeRuntime::operator=(OobleckAudioVaeRuntime &&) noexcept = default;

void OobleckAudioVaeRuntime::prepare_encode(int64_t frames) {
    if (frames <= 0) throw std::runtime_error("Oobleck audio VAE encode graph initialization failed");
    if (impl_->options.release_inactive_buffers && impl_->decode_graph)
        impl_->decode_graph->release_buffers();
    if (!impl_->encode_graph || !impl_->encode_graph->matches(frames)) {
        impl_->encode_graph.reset();
        impl_->encode_graph = std::make_unique<Impl::EncodeGraph>(*impl_->execution, impl_->config,
            impl_->options, impl_->require_weights(), frames);
    }
    try {
        impl_->encode_graph->prepare();
    } catch (...) {
        impl_->encode_graph.reset();
        throw;
    }
}

void OobleckAudioVaeRuntime::prepare_decode(int64_t batch, int64_t latent_frames) {
    if (batch <= 0 || latent_frames <= 0)
        throw std::runtime_error("Oobleck audio VAE decode graph initialization failed");
    if (impl_->options.release_inactive_buffers && impl_->encode_graph)
        impl_->encode_graph->release_buffers();
    if (!impl_->decode_graph || !impl_->decode_graph->matches(batch, latent_frames)) {
        impl_->decode_graph.reset();
        impl_->decode_graph = std::make_unique<Impl::DecodeGraph>(*impl_->execution, impl_->config,
            impl_->options, impl_->require_weights(), batch, latent_frames);
    }
    try {
        impl_->decode_graph->prepare();
    } catch (...) {
        impl_->decode_graph.reset();
        throw;
    }
}

std::vector<float> OobleckAudioVaeRuntime::encode_planar(const std::vector<float> & planar_audio, int64_t frames) {
    const auto start = Clock::now();
    if (impl_->config.resampling_shortcuts) {
        const auto & strides = impl_->config.strides;
        const auto hop = std::accumulate(strides.begin(), strides.end(), int64_t{1}, std::multiplies<int64_t>());
        if (frames % hop != 0) throw std::invalid_argument("Oobleck shortcut input requires complete latent hops");
    }
    prepare_encode(frames);
    auto out = impl_->encode_graph->run(planar_audio);
    engine::debug::timing_log_scalar("framework.oobleck_audio_vae.encode_planar_ms", engine::debug::elapsed_ms(start));
    return out;
}

std::vector<float> OobleckAudioVaeRuntime::decode_planar(const std::vector<float> & latents, int64_t batch, int64_t latent_frames) {
    const auto start = Clock::now();
    prepare_decode(batch, latent_frames);
    auto out = impl_->decode_graph->run(latents);
    engine::debug::timing_log_scalar("framework.oobleck_audio_vae.decode_planar_ms", engine::debug::elapsed_ms(start));
    return out;
}

std::vector<runtime::AudioBuffer> OobleckAudioVaeRuntime::decode(const std::vector<float> & latents, int64_t batch, int64_t latent_frames) {
    const auto total_start = Clock::now();
    auto planar = decode_planar(latents, batch, latent_frames);
    const int64_t frames = static_cast<int64_t>(planar.size()) / (batch * impl_->config.audio_channels);
    std::vector<runtime::AudioBuffer> out;
    out.reserve(static_cast<size_t>(batch));
    const auto interleave_start = Clock::now();
    for (int64_t b = 0; b < batch; ++b) {
        runtime::AudioBuffer audio;
        audio.sample_rate = static_cast<int>(impl_->config.sample_rate);
        audio.channels = static_cast<int>(impl_->config.audio_channels);
        audio.samples.assign(static_cast<size_t>(frames * impl_->config.audio_channels), 0.0F);
        for (int64_t c = 0; c < impl_->config.audio_channels; ++c) {
            for (int64_t t = 0; t < frames; ++t) {
                audio.samples[static_cast<size_t>(t * impl_->config.audio_channels + c)] =
                    planar[static_cast<size_t>((b * impl_->config.audio_channels + c) * frames + t)];
            }
        }
        out.push_back(std::move(audio));
    }
    engine::debug::timing_log_scalar("framework.oobleck_audio_vae.decode.interleave_ms", engine::debug::elapsed_ms(interleave_start));
    engine::debug::timing_log_scalar("framework.oobleck_audio_vae.decode.audio_frames", frames);
    engine::debug::timing_log_scalar("framework.oobleck_audio_vae.decode.full_ms", engine::debug::elapsed_ms(total_start));
    return out;
}

void OobleckAudioVaeRuntime::release_runtime_graphs() {
    impl_->encode_graph.reset();
    impl_->decode_graph.reset();
}

}  // namespace engine::codecs
