#include "engine/framework/modules/speech_encoders/s3_tokenizer_runtime.h"

#include "engine/framework/audio/mel_spectrogram_frontend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/streaming_conv_modules.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/modules/positional_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::modules {

audio::MelSpectrogramFeatures s3_log_mel(const runtime::AudioBuffer & input, int64_t bins) {
    audio::MelSpectrogramFrontendConfig config;
    config.sample_rate = 16000;
    config.n_fft = 400;
    config.hop_length = 160;
    config.win_length = 400;
    config.n_mels = bins;
    config.mel_fmax = 8000.0f;
    config.window = audio::MelHannWindow::Periodic;
    config.stft_center = true;
    config.waveform_padding = audio::MelWaveformPadding::None;
    config.spectrum_mode = audio::MelSpectrumMode::PowerBeforeProjection;
    config.value_transform = audio::MelValueTransform::Log10;
    config.log_floor = 1.0e-10;
    config.drop_last_frames = 1;
    config.log_dynamic_range = 8.0f;
    config.log_shift = 4.0f;
    config.log_divisor = 4.0f;
    config.resample_mode = audio::MelResampleMode::SoxrQualityActualLength;
    config.require_mono = true;
    return audio::get_cached_mel_spectrogram_frontend(config)->extract_audio(input.samples, input.sample_rate, input.channels);
}

namespace {

core::TensorValue view_bthd_from_btc_chunk(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    int64_t start,
    int64_t time,
    int64_t heads,
    int64_t head_dim) {
    auto * view = ggml_view_4d(
        ctx.ggml,
        input.tensor,
        head_dim,
        heads,
        time,
        input.shape.dims[0],
        static_cast<size_t>(head_dim) * sizeof(float),
        input.tensor->nb[1],
        input.tensor->nb[2],
        static_cast<size_t>(start) * sizeof(float));
    return core::wrap_tensor(
        view,
        core::TensorShape::from_dims({input.shape.dims[0], time, heads, head_dim}),
        input.type);
}

struct Block {
    NormWeights attn_ln;
    LinearWeights attn_qkv_packed;
    LinearWeights attn_out;
    DepthwiseConv1dWeights fsmn;
    NormWeights mlp_ln;
    LinearWeights mlp_fc1;
    LinearWeights mlp_fc2;
};

struct Weights {
    Conv1dWeights conv1, conv2;
    std::vector<Block> blocks;
    LinearWeights quantizer_project_down;
};

struct TokenGraph {
    core::PreparedGraph prepared;
    const int64_t frames;
    int64_t steps;
    core::TensorValue input_, quant_out_;

    TokenGraph(const core::ExecutionContext & execution, const Weights & weights,
               const S3TokenizerConfig & config, int64_t input_frames)
        : prepared(execution, {"s3_tokenizer", 32ull << 20, 65536}), frames(input_frames) {
        auto & ctx = prepared.build_context();
        constexpr int64_t batch = 1;
        const int64_t input_mels = config.input_mels;
        const int64_t channels = config.channels;
        const int64_t heads = config.heads;
        const int64_t head_dim = channels / heads;
        const int64_t half_head_dim = head_dim / 2;
        input_ = core::make_tensor(
            ctx,
            GGML_TYPE_F32,
            core::TensorShape::from_dims({batch, input_mels, input_frames}));

        auto x = Conv1dModule({
            input_mels,
            channels,
            config.conv_kernel,
            static_cast<int>(config.conv_stride),
            static_cast<int>(config.conv_kernel / 2),
            1,
            true,
        }).build(ctx, input_, weights.conv1);
        x = GeluModule({GeluApproximation::ExactErf}).build(ctx, x);

        x = Conv1dModule({
            channels,
            channels,
            config.conv_kernel,
            static_cast<int>(config.conv_stride),
            static_cast<int>(config.conv_kernel / 2),
            1,
            true,
        }).build(ctx, x, weights.conv2);
        x = GeluModule({GeluApproximation::ExactErf}).build(ctx, x);
        steps = x.shape.dims[2];

        auto cos_ = core::make_tensor(
            ctx,
            GGML_TYPE_F32,
            core::TensorShape::from_dims({1, steps, heads, half_head_dim}));
        auto sin_ = core::make_tensor(
            ctx,
            GGML_TYPE_F32,
            core::TensorShape::from_dims({1, steps, heads, half_head_dim}));
        // The RoPE tables are written once, after allocation, and the graph is reused for every
        // clip of the same length. ggml-alloc frees and reuses the memory of any tensor that is
        // not an output after its last use, so keep them as outputs.
        ggml_set_input(cos_.tensor);
        ggml_set_output(cos_.tensor);
        ggml_set_input(sin_.tensor);
        ggml_set_output(sin_.tensor);

        auto seq = TransposeModule({{0, 2, 1, 3}, x.shape.rank}).build(ctx, x);
        for (const auto & block : weights.blocks) {
            auto norm = LayerNormModule({channels, config.norm_epsilon, true, true}).build(ctx, seq, block.attn_ln);
            auto qkv = LinearModule({
                channels,
                channels * 3,
                true,
                GGML_PREC_DEFAULT,
            }).build(ctx, norm, block.attn_qkv_packed);
            qkv = core::ensure_backend_addressable_layout(ctx, qkv);

            auto q = view_bthd_from_btc_chunk(ctx, qkv, 0, steps, heads, head_dim);
            auto k = view_bthd_from_btc_chunk(ctx, qkv, channels, steps, heads, head_dim);
            auto v_flat = SliceModule({2, 2 * channels, channels}).build(ctx, qkv);
            auto v_bct = TransposeModule({{0, 2, 1, 3}, v_flat.shape.rank}).build(ctx, v_flat);
            auto fsmn = DepthwiseConv1dModule({channels, config.fsmn_kernel, 1,
                static_cast<int>(config.fsmn_kernel / 2), 1, false}).build(ctx, v_bct, block.fsmn);
            fsmn = AddModule{}.build(ctx, fsmn, v_bct);
            fsmn = TransposeModule({{0, 2, 1, 3}, fsmn.shape.rank}).build(ctx, fsmn);

            auto v = view_bthd_from_btc_chunk(ctx, qkv, 2 * channels, steps, heads, head_dim);

            q = SplitRoPEModule({head_dim}).build(ctx, q, cos_, sin_);
            k = SplitRoPEModule({head_dim}).build(ctx, k, cos_, sin_);

            q = TransposeModule({{0, 2, 1, 3}, q.shape.rank}).build(ctx, q);
            k = TransposeModule({{0, 2, 1, 3}, k.shape.rank}).build(ctx, k);
            v = TransposeModule({{0, 2, 1, 3}, v.shape.rank}).build(ctx, v);

            auto context = ScaledDotProductAttentionModule({
                head_dim,
                ScaledDotProductAttentionLowering::Explicit,
                GGML_PREC_DEFAULT,
                AttentionCausality::NonCausal,
            }).build(ctx, q, k, v);
            context = core::ensure_backend_addressable_layout(ctx, context);
            context = core::reshape_tensor(
                ctx,
                context,
                core::TensorShape::from_dims({batch, steps, channels}));
            auto attn_out = LinearModule({
                channels,
                channels,
                true,
                GGML_PREC_DEFAULT,
            }).build(ctx, context, block.attn_out);

            seq = AddModule{}.build(ctx, AddModule{}.build(ctx, seq, attn_out), fsmn);

            auto mlp_in = LayerNormModule({channels, config.norm_epsilon, true, true}).build(ctx, seq, block.mlp_ln);
            auto ff = LinearModule({
                channels,
                config.ffn_channels,
                true,
                GGML_PREC_DEFAULT,
            }).build(ctx, mlp_in, block.mlp_fc1);
            ff = GeluModule({GeluApproximation::ExactErf}).build(ctx, ff);
            ff = LinearModule({
                config.ffn_channels,
                channels,
                true,
                GGML_PREC_DEFAULT,
            }).build(ctx, ff, block.mlp_fc2);
            seq = AddModule{}.build(ctx, seq, ff);
        }

        quant_out_ = LinearModule({
            channels,
            config.quantizer_dim,
            true,
            GGML_PREC_DEFAULT,
        }).build(ctx, seq, weights.quantizer_project_down);
        ggml_set_name(quant_out_.tensor, "framework_s3tokenizer_quant_out");

        ggml_build_forward_expand(prepared.graph(), quant_out_.tensor);
        prepared.allocate();

        std::vector<float> cos_values(static_cast<size_t>(steps * heads * half_head_dim), 0.0f);
        std::vector<float> sin_values(static_cast<size_t>(steps * heads * half_head_dim), 0.0f);
        for (int64_t t = 0; t < steps; ++t) {
            for (int64_t head = 0; head < heads; ++head) {
                for (int64_t i = 0; i < half_head_dim; ++i) {
                    const float inv_freq =
                        1.0f / std::pow(config.rope_base, static_cast<float>(2 * i) / static_cast<float>(head_dim));
                    const float angle = static_cast<float>(t) * inv_freq;
                    const size_t offset = static_cast<size_t>((t * heads + head) * half_head_dim + i);
                    cos_values[offset] = std::cos(angle);
                    sin_values[offset] = std::sin(angle);
                }
            }
        }
        core::write_tensor_f32(cos_, cos_values);
        core::write_tensor_f32(sin_, sin_values);
    }

    S3TokenizerOutputs run(const std::vector<float> & mel, const S3TokenizerConfig & config) {
        core::write_tensor_f32(input_, mel);
        prepared.compute();
        const auto down = core::read_tensor_f32(quant_out_.tensor);
        S3TokenizerOutputs outputs;
        outputs.token_count = steps;
        outputs.tokens.resize(static_cast<size_t>(steps));
        for (int64_t t = 0; t < steps; ++t) {
            int token = 0;
            for (int64_t d = config.quantizer_dim; d-- > 0;) {
                const float value = std::tanh(down[t * config.quantizer_dim + d]) * config.quantizer_scale;
                const int level = static_cast<int>(std::nearbyint(value)) + 1;
                token = token * 3 + level;
            }
            outputs.tokens[t] = token;
        }
        return outputs;
    }
};

}  // namespace

struct S3TokenizerRuntime::Impl {
    const core::ExecutionContext & execution;
    S3TokenizerConfig config;
    core::BackendWeightStore store;
    Weights weights;
    std::mutex mutex;
    std::unique_ptr<TokenGraph> graph;

    Impl(const core::ExecutionContext & context, const assets::TensorSource & source, const S3TokenizerConfig & cfg)
        : execution(context), config(cfg),
          store(context.backend(), context.backend_type(), "s3_tokenizer.weights", cfg.weight_context_bytes) {
        if (config.heads <= 0 || config.channels <= 0 || config.channels % config.heads ||
            (config.channels / config.heads) % 2) {
            throw std::invalid_argument("S3 tokenizer requires even-width attention heads");
        }
        if (config.conv_stride <= 0 || config.conv_kernel % 2 != 1 || config.fsmn_kernel % 2 != 1)
            throw std::invalid_argument("S3 subsampling requires a positive stride and odd convolution kernels");
        // Each dimension contributes one ternary digit to an int32 speech token.
        if (config.quantizer_dim < 1 || config.quantizer_dim > 19)
            throw std::invalid_argument("S3 ternary quantizer requires 1 to 19 dimensions");
        const auto storage = config.weight_storage_type;
        const auto channels = config.channels;
        const auto encoder = config.tensor_prefix + ".encoder";
        weights.conv1 = binding::conv1d_from_source(store, source, encoder + ".conv1", storage,
                                                   channels, config.input_mels, config.conv_kernel, true);
        weights.conv2 = binding::conv1d_from_source(store, source, encoder + ".conv2", storage,
                                                   channels, channels, config.conv_kernel, true);
        for (size_t i = 0; ; ++i) {
            const auto prefix = encoder + ".blocks." + std::to_string(i);
            if (!source.has_tensor(prefix + ".attn_ln.weight")) break;
            auto & block = weights.blocks.emplace_back();
            block.attn_ln = binding::norm_from_source(store, source, prefix + ".attn_ln", channels);
            // S3 stores separate projections. Only query and value have biases.
            std::vector<float> matrix(3 * channels * channels);
            std::vector<float> bias(3 * channels, 0.0f);
            int64_t offset = 0;
            for (const auto * name : {"query", "key", "value"}) {
                const auto projection = prefix + ".attn." + name;
                const auto w = source.require_f32(projection + ".weight", {channels, channels});
                std::copy(w.begin(), w.end(), matrix.begin() + offset * channels);
                if (offset != channels) {
                    const auto b = source.require_f32(projection + ".bias", {channels});
                    std::copy(b.begin(), b.end(), bias.begin() + offset);
                }
                offset += channels;
            }
            block.attn_qkv_packed.weight = store.make_from_f32(
                core::TensorShape::from_dims({3 * channels, channels}), storage, std::move(matrix));
            block.attn_qkv_packed.bias = store.make_f32(core::TensorShape::from_dims({3 * channels}), std::move(bias));
            block.attn_out = binding::linear_from_source(store, source, prefix + ".attn.out", storage, channels, channels, true);
            block.fsmn = binding::depthwise_conv1d_from_source(
                store, source, prefix + ".attn.fsmn_block", storage, channels, config.fsmn_kernel, false);
            block.mlp_ln = binding::norm_from_source(store, source, prefix + ".mlp_ln", channels);
            block.mlp_fc1 = binding::linear_from_source(
                store, source, prefix + ".mlp.0", storage, config.ffn_channels, channels, true);
            block.mlp_fc2 = binding::linear_from_source(
                store, source, prefix + ".mlp.2", storage, channels, config.ffn_channels, true);
        }
        if (weights.blocks.empty()) throw std::runtime_error("S3 tokenizer has no encoder blocks");
        weights.quantizer_project_down = binding::linear_from_source(
            store, source, config.tensor_prefix + ".quantizer._codebook.project_down",
            storage, config.quantizer_dim, channels, true);
        store.upload();
    }
};

S3TokenizerRuntime::S3TokenizerRuntime(const core::ExecutionContext & execution,
                                       const assets::TensorSource & source, const S3TokenizerConfig & config)
    : impl_(std::make_unique<Impl>(execution, source, config)) {}

S3TokenizerRuntime::~S3TokenizerRuntime() = default;
S3TokenizerRuntime::S3TokenizerRuntime(S3TokenizerRuntime &&) noexcept = default;
S3TokenizerRuntime & S3TokenizerRuntime::operator=(S3TokenizerRuntime &&) noexcept = default;

S3TokenizerOutputs S3TokenizerRuntime::tokenize(
    const runtime::AudioBuffer & audio, std::optional<int64_t> max_tokens) const {
    auto mel = s3_log_mel(audio, impl_->config.input_mels);
    const auto & config = impl_->config;
    // Both subsampling convolutions use the same stride. Normalize the full
    // spectrogram before cropping so its dynamic range stays unchanged.
    const auto stride = config.conv_stride * config.conv_stride;
    if (max_tokens && *max_tokens > 0 && *max_tokens <= (mel.frames - 1) / stride) {
        const auto limit = *max_tokens * stride;
        for (int64_t m = 1; m < mel.mel_bins; ++m) {
            std::memmove(mel.values.data() + m * limit, mel.values.data() + m * mel.frames, limit * sizeof(float));
        }
        mel.values.resize(mel.mel_bins * limit);
        mel.frames = limit;
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto & graph = impl_->graph;
    if (!graph || graph->frames != mel.frames) {
        graph = std::make_unique<TokenGraph>(impl_->execution, impl_->weights, config, mel.frames);
    }
    return graph->run(mel.values, config);
}

void S3TokenizerRuntime::release_graphs() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->graph.reset();
}

size_t S3TokenizerRuntime::cached_graph_count() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->graph ? 1 : 0;
}

}  // namespace engine::modules
