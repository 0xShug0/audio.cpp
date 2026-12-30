#include "engine/community_models/lfm2_audio/audio_encoder.h"
#include "engine/framework/modules/speech_encoders/conformer_encoder_runtime.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/core/graph_workspace.h"
#include "engine/framework/core/matmul_weight_store.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/conformer_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/weight_binding.h"
#include "engine/framework/runtime/errors.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::community_models::lfm2_audio {
namespace {

namespace modules = engine::modules;
namespace binding = engine::modules::binding;

// The "preprocessor" block of the checkpoint config (the JP checkpoint has the
// same one); the GGUF does not carry it:
// https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B/blob/c362a0625dfe45aa588dce5f0ada28a7e5707628/config.json
// window_size 0.025 s and window_stride 0.01 s are 400 and 160 samples.
constexpr int64_t kSampleRate = 16000;
constexpr int64_t kFftSize = 512;
constexpr int64_t kWindowLength = 400;
constexpr int64_t kHopLength = 160;
// Not in the config: AudioToMelSpectrogramPreprocessor's default
// (model/conformer/processor.py). Its dither only applies in training.
constexpr float kPreemphasis = 0.97f;

constexpr size_t kWeightContextBytes = 16ull * 1024ull * 1024ull;
constexpr size_t kGraphArenaBytes = 64ull * 1024ull * 1024ull;
constexpr size_t kGraphNodes = 32768;
// 30 s of features: 100 frames per second plus the zeroed last frame.
constexpr int64_t kMaxRetainedFrames = 3001;
constexpr double kPi = 3.14159265358979323846;

// torch.hann_window(win_length, periodic=False), as FilterbankFeatures builds it.
std::vector<float> symmetric_hann_window(int64_t length) {
    std::vector<float> window(static_cast<size_t>(length));
    for (int64_t i = 0; i < length; ++i) {
        window[static_cast<size_t>(i)] =
            static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(length - 1)));
    }

    return window;
}

double slaney_hz_to_mel(double hz) {
    constexpr double kLinearSlope = 200.0 / 3.0;
    constexpr double kMinLogHz = 1000.0;
    const double min_log_mel = kMinLogHz / kLinearSlope;
    const double log_step = std::log(6.4) / 27.0;

    return hz >= kMinLogHz ? min_log_mel + std::log(hz / kMinLogHz) / log_step : hz / kLinearSlope;
}

double slaney_mel_to_hz(double mel) {
    constexpr double kLinearSlope = 200.0 / 3.0;
    constexpr double kMinLogHz = 1000.0;
    const double min_log_mel = kMinLogHz / kLinearSlope;
    const double log_step = std::log(6.4) / 27.0;

    return mel >= min_log_mel ? kMinLogHz * std::exp(log_step * (mel - min_log_mel)) : kLinearSlope * mel;
}

// librosa.filters.mel(sr, n_fft, n_mels, fmin=0, fmax=sr/2, norm="slaney") as
// FilterbankFeatures calls it, computed in double like librosa and stored as
// [n_mels, n_fft / 2 + 1].
audio::AudioTensor slaney_filterbank(int64_t n_mels) {
    const int64_t bins = kFftSize / 2 + 1;
    const double mel_min = slaney_hz_to_mel(0.0);
    const double mel_max = slaney_hz_to_mel(static_cast<double>(kSampleRate) / 2.0);

    std::vector<double> edges(static_cast<size_t>(n_mels + 2));
    const double step = (mel_max - mel_min) / static_cast<double>(n_mels + 1);
    for (int64_t i = 0; i < n_mels + 2; ++i) {
        edges[static_cast<size_t>(i)] = slaney_mel_to_hz(mel_min + static_cast<double>(i) * step);
    }

    edges.back() = slaney_mel_to_hz(mel_max);

    audio::AudioTensor out;
    out.shape = {n_mels, bins};
    out.values.assign(static_cast<size_t>(n_mels * bins), 0.0f);
    for (int64_t m = 0; m < n_mels; ++m) {
        const double left = edges[static_cast<size_t>(m)];
        const double center = edges[static_cast<size_t>(m + 1)];
        const double right = edges[static_cast<size_t>(m + 2)];
        const double norm = 2.0 / (right - left);

        for (int64_t k = 0; k < bins; ++k) {
            const double hz = static_cast<double>(k) * static_cast<double>(kSampleRate) / static_cast<double>(kFftSize);
            const double lower = (hz - left) / (center - left);
            const double upper = (right - hz) / (right - center);
            const double weight = std::max(0.0, std::min(lower, upper));
            out.values[static_cast<size_t>(m * bins + k)] = static_cast<float>(weight * norm);
        }
    }

    return out;
}

// The log guard (+2^-24), the per-feature normalization (std + 1e-5), the
// frame count and the zeroed last frame are NemoMelFrontend's NeMo mode, which
// follows FilterbankFeatures and normalize_batch. The statistics are taken in
// double: over digital silence every frame of a bin is equal, and float32
// rounding in the mean, divided by the 1e-5 std, would turn into features near
// +-1 that the model transcribes as words.
audio::NemoMelFrontend make_frontend(int64_t n_mels) {
    audio::NemoMelFrontendConfig config;
    config.sample_rate = kSampleRate;
    config.n_mels = n_mels;
    config.stft = {kFftSize, kHopLength, kWindowLength, true, audio::STFTPadMode::Constant};
    config.preemphasis = kPreemphasis;
    config.window = audio::MelWindow::FromArgument;
    config.mel_bank = audio::MelBank::FromArgument;
    config.mel_path = audio::MelPath::LogMelSpectrogram;
    config.norm = audio::MelNorm::PerBinF64;
    config.layout = audio::MelLayout::FeatureMajor;

    return audio::NemoMelFrontend(config, symmetric_hann_window(kWindowLength), slaney_filterbank(n_mels));
}

struct EncoderWeights {
    std::unique_ptr<core::MatmulWeightStore> stores;
    modules::DepthwiseConvSubsamplingWeights subsampling;
    std::vector<modules::RelativeConformerBlockWeights> blocks;
    modules::NormWeights adapter_norm;
    modules::LinearWeights adapter_fc1;
    modules::LinearWeights adapter_fc2;
};

// llama.cpp's converter stores the subsampling conv biases as [C, 1, 1]
// (ConformerAudioModel.modify_tensors).
modules::Conv2dWeights load_conv2d(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const std::string & prefix,
    int64_t out_channels,
    int64_t in_channels,
    int64_t kernel) {
    modules::Conv2dWeights weights;
    weights.weight = store.load_tensor(
        source, prefix + ".weight", assets::TensorStorageType::F32, {out_channels, in_channels, kernel, kernel});

    const auto bias = source.require_f32(prefix + ".bias", {out_channels, 1, 1});
    weights.bias = store.make_tensor(
        core::TensorShape::from_dims({out_channels}), GGML_TYPE_F32, bias.data(), bias.size() * sizeof(float));
    return weights;
}

EncoderWeights load_encoder_weights(
    const assets::TensorSource & source, const Lfm2FastConformerEncoderConfig & config, core::ExecutionContext & execution, bool cpu_repack) {
    EncoderWeights out;
    out.stores = std::make_unique<core::MatmulWeightStore>(execution, "lfm2_audio.encoder.weights", kWeightContextBytes,
        cpu_repack ? core::MatmulWeightStore::Repack::Supported : core::MatmulWeightStore::Repack::Disabled);
    auto & store = out.stores->plain();

    // The linears' weights, linear_pos included, go through load_matmul,
    // being only ever src0 of LinearModule's ggml_mul_mat.
    const auto linear = [&](const std::string & name) {
        modules::LinearWeights weights;
        weights.weight = out.stores->load_matmul(source, name + ".weight", binding::tensor_shape_from_source(source, name + ".weight"));
        weights.bias = binding::f32_tensor_from_named_source(store, source, name + ".bias");
        return weights;
    };
    const auto norm = [&](const std::string & name) {
        return binding::norm_from_named_source(store, source, name + ".weight", name + ".bias");
    };

    const int64_t channels = config.subsampling_channels;
    const int64_t d = config.hidden_size;

    // ConvSubsampling "dw_striding" layer indices (model/conformer/subsampling.py):
    // 0 conv, 2/5 depthwise, 3/6 pointwise; the rest are ReLUs.
    out.subsampling.input_conv = load_conv2d(store, source, "a.conv1d.0", channels, 1, 3);
    out.subsampling.stages.resize(2);
    out.subsampling.stages[0].depthwise = load_conv2d(store, source, "a.conv1d.2", channels, 1, 3);
    out.subsampling.stages[0].pointwise = load_conv2d(store, source, "a.conv1d.3", channels, channels, 1);
    out.subsampling.stages[1].depthwise = load_conv2d(store, source, "a.conv1d.5", channels, 1, 3);
    out.subsampling.stages[1].pointwise = load_conv2d(store, source, "a.conv1d.6", channels, channels, 1);
    out.subsampling.projection = linear("a.pre_encode.out");

    const int64_t head_dim = d / config.num_heads;
    for (int64_t layer = 0; layer < config.num_layers; ++layer) {
        const std::string p = "a.blk." + std::to_string(layer);
        modules::RelativeConformerBlockWeights w;

        w.ffn1_norm = norm(p + ".ffn_norm");
        w.ffn1_fc1 = linear(p + ".ffn_up");
        w.ffn1_fc2 = linear(p + ".ffn_down");

        w.norm1 = norm(p + ".ln1");
        const auto q = linear(p + ".attn_q");
        const auto k = linear(p + ".attn_k");
        const auto v = linear(p + ".attn_v");
        const auto o = linear(p + ".attn_out");

        w.self_attention.attention.q_weight = q.weight;
        w.self_attention.attention.q_bias = q.bias;
        w.self_attention.attention.k_weight = k.weight;
        w.self_attention.attention.k_bias = k.bias;
        w.self_attention.attention.v_weight = v.weight;
        w.self_attention.attention.v_bias = v.bias;
        w.self_attention.attention.out_weight = o.weight;
        w.self_attention.attention.out_bias = o.bias;

        w.self_attention.pos_weight = out.stores->load_matmul(source, p + ".linear_pos.weight", {d, d});
        w.self_attention.pos_bias_u = store.load_f32_tensor(source, p + ".pos_bias_u", {config.num_heads, head_dim});
        w.self_attention.pos_bias_v = store.load_f32_tensor(source, p + ".pos_bias_v", {config.num_heads, head_dim});

        w.conv.norm = norm(p + ".norm_conv");
        w.conv.pointwise_in = linear(p + ".conv_pw1");
        w.conv.pointwise_out = linear(p + ".conv_pw2");
        // The converter squeezes the depthwise kernel to [d, K].
        w.conv.depthwise.weight = store.load_tensor_as_shape(
            source, p + ".conv_dw.weight", assets::TensorStorageType::F32, {d, config.conv_kernel_size},
            core::TensorShape::from_dims({d, 1, config.conv_kernel_size}));
        w.conv.depthwise.bias = store.load_f32_tensor(source, p + ".conv_dw.bias", {d});
        // The converter folds BatchNorm into a per-channel scale and bias
        // (ConformerAudioModel.modify_tensors).
        w.conv.depthwise_norm = {
            store.load_f32_tensor(source, p + ".conv_norm.weight", {d}),
            store.load_f32_tensor(source, p + ".conv_norm.bias", {d})};

        w.norm2 = norm(p + ".ffn_norm_1");
        w.ffn2_fc1 = linear(p + ".ffn_up_1");
        w.ffn2_fc2 = linear(p + ".ffn_down_1");
        w.final_norm = norm(p + ".ln2");

        out.blocks.push_back(std::move(w));
    }

    // Adapter: LayerNorm -> Linear -> GELU -> Linear (mm.a.mlp.{0,1,3}).
    out.adapter_norm = norm("mm.a.mlp.0");
    out.adapter_fc1 = linear("mm.a.mlp.1");
    out.adapter_fc2 = linear("mm.a.mlp.3");

    out.stores->upload();
    return out;
}

// The table for the longest chunk so far serves every shorter one: positions
// +(n-1) .. -(n-1) are its middle 2n-1 rows, and each value depends only on
// the position and the channel, so they are the same numbers.
class RelativePositionTable {
public:
    explicit RelativePositionTable(int64_t d_model) : d_model_(d_model) {}

    // Rows +(steps-1) .. -(steps-1), 2 * steps - 1 of them.
    [[nodiscard]] const float * rows(int64_t steps) {
        if (steps > steps_) {
            values_ = modules::conformer_relative_positions(d_model_, steps, steps);
            steps_ = steps;
        }

        return values_.data() + (steps_ - steps) * d_model_;
    }

    void clear() {
        values_ = {};
        steps_ = 0;
    }

private:
    int64_t d_model_;
    int64_t steps_ = 0;
    std::vector<float> values_;
};

}  // namespace

struct Lfm2FastConformerEncoderRuntime::Impl {
    Impl(std::shared_ptr<const assets::TensorSource> source_in,
         const Lfm2FastConformerEncoderConfig & config_in,
         core::ExecutionContext & execution_in,
         bool cpu_repack)
        : source(std::move(source_in)),
          config(config_in),
          execution(execution_in),
          weights(load_encoder_weights(*source, config_in, execution_in, cpu_repack)),
          positions(config_in.hidden_size) {}

    void prepare(int64_t frames) {
        if (encoder && frames_ == frames) return;
        if (encoder) encoder->reset();
        else encoder = std::make_unique<modules::ConformerEncoderRuntime>(execution,
            core::PreparedGraphConfig{"lfm2_audio.encoder", kGraphArenaBytes, kGraphNodes});
        auto & ctx = encoder->context();
        auto input = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, frames, config.n_mels}));
        ggml_set_input(input.tensor);
        input_ = input.tensor;

        auto x = modules::DepthwiseConvSubsamplingModule({config.n_mels, config.hidden_size, config.subsampling_channels})
                     .build(ctx, input, weights.subsampling);

        steps_ = x.shape.dims[1];
        auto pos = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, 2 * steps_ - 1, config.hidden_size}));
        // The position table depends on the length only, so it is set once.
        // As an output, the allocator does not reuse its memory during compute.
        ggml_set_input(pos.tensor);
        ggml_set_output(pos.tensor);

        modules::ConformerBlockConfig block_config{
            config.hidden_size, config.num_heads, config.intermediate_size, config.conv_kernel_size, config.layer_norm_eps};
        block_config.contiguous_glu_gate = true;
        x = encoder->build_relative(x, block_config, weights.blocks, {pos, {}, {}});

        x = modules::LayerNormModule({config.hidden_size, config.layer_norm_eps}).build(ctx, x, weights.adapter_norm);
        x = modules::LinearModule({config.hidden_size, config.adapter_hidden_size, true}).build(ctx, x, weights.adapter_fc1);
        x = modules::GeluModule({modules::GeluApproximation::ExactErf}).build(ctx, x);
        x = modules::LinearModule({config.adapter_hidden_size, config.output_size, true}).build(ctx, x, weights.adapter_fc2);

        x = core::ensure_backend_addressable_layout(ctx, x);
        ggml_set_output(x.tensor);
        output_ = x.tensor;

        ggml_build_forward_expand(encoder->graph(), output_);
        core::validate_backend_graph_with_cpu_extra_buffers(execution.backend(), encoder->graph(), "LFM2-Audio encoder graph");
        try {
            encoder->prepare();
        } catch (const core::GraphWorkspace::AllocationError &) {
            throw runtime::CapacityError(
                "LFM2-Audio encoder graph does not fit in device memory for " + std::to_string(frames) + " feature frames");
        }
        ggml_backend_tensor_set(pos.tensor, positions.rows(steps_), 0, ggml_nbytes(pos.tensor));
        frames_ = frames;
    }

    Lfm2AudioEmbeddings run(const Lfm2AudioFeatures & features) {
        // The graph input is time-major, the features are feature-major.
        std::vector<float> time_major(static_cast<size_t>(frames_ * config.n_mels));
        for (int64_t t = 0; t < frames_; ++t) {
            for (int64_t m = 0; m < config.n_mels; ++m) {
                time_major[static_cast<size_t>(t * config.n_mels + m)] = features.values[static_cast<size_t>(m * frames_ + t)];
            }
        }

        ggml_backend_tensor_set(input_, time_major.data(), 0, time_major.size() * sizeof(float));

        core::set_backend_threads(execution.backend(), std::max(1, execution.config().threads));
        encoder->compute();
        ggml_backend_synchronize(execution.backend());

        Lfm2AudioEmbeddings out;
        out.tokens = steps_;
        out.hidden_size = config.output_size;
        out.values.resize(static_cast<size_t>(steps_ * config.output_size));
        ggml_backend_tensor_get(output_, out.values.data(), 0, out.values.size() * sizeof(float));
        return out;
    }

    // Chunks of the same length reuse the graph. A new length builds a new
    // graph in the same compute buffer, which grows to the longest chunk kept.
    Lfm2AudioEmbeddings encode(const Lfm2AudioFeatures & features) {
        const auto start = std::chrono::steady_clock::now();
        Lfm2AudioEmbeddings out;
        try {
            prepare(features.frames);
            out = run(features);
        } catch (...) {
            reset();
            throw;
        }

        // The buffer grows with the chunk. Only one the size of a default 30 s
        // chunk is kept for the next, so a single long input
        // (audio_chunk_mode=none, or a larger audio_chunk_seconds) does not
        // leave its buffer behind.
        if (features.frames > kMaxRetainedFrames) {
            reset();
        }

        debug::timing_log_scalar("lfm2_audio.encoder.ms", engine::debug::elapsed_ms(start));
        return out;
    }

    // Frees the graph, its compute buffer and the position table, as a new
    // runtime has none of them.
    void reset() {
        encoder.reset();
        frames_ = 0;
        positions.clear();
    }

    std::shared_ptr<const assets::TensorSource> source;
    Lfm2FastConformerEncoderConfig config;
    core::ExecutionContext & execution;
    EncoderWeights weights;
    RelativePositionTable positions;
    std::unique_ptr<modules::ConformerEncoderRuntime> encoder;
    int64_t frames_ = 0;
    int64_t steps_ = 0;
    ggml_tensor * input_ = nullptr;
    ggml_tensor * output_ = nullptr;
};

Lfm2AudioFeatureExtractor::Lfm2AudioFeatureExtractor(int64_t n_mels, int threads)
    : n_mels_(n_mels), threads_(static_cast<size_t>(std::max(1, threads))), frontend_(make_frontend(n_mels)) {}

Lfm2AudioFeatures Lfm2AudioFeatureExtractor::extract(const std::vector<float> & samples) const {
    if (samples.size() < static_cast<size_t>(kHopLength)) {
        throw std::runtime_error("LFM2-Audio needs at least 10 ms of audio");
    }

    const auto features = frontend_.extract_mono(samples, {true, audio::ValidFrameRule::FloorHops}, threads_);

    Lfm2AudioFeatures out;
    out.n_mels = n_mels_;
    out.frames = features.raw_frames;
    out.values.assign(features.values.begin(), features.values.begin() + out.n_mels * out.frames);
    return out;
}

Lfm2FastConformerEncoderRuntime::Lfm2FastConformerEncoderRuntime(
    std::shared_ptr<const assets::TensorSource> source,
    const Lfm2FastConformerEncoderConfig & config,
    core::ExecutionContext & execution,
    bool cpu_repack)
    : impl_(std::make_unique<Impl>(std::move(source), config, execution, cpu_repack)) {}

Lfm2FastConformerEncoderRuntime::~Lfm2FastConformerEncoderRuntime() = default;

Lfm2AudioEmbeddings Lfm2FastConformerEncoderRuntime::encode(const Lfm2AudioFeatures & features) {
    if (features.n_mels != impl_->config.n_mels || features.frames <= 0 ||
        static_cast<int64_t>(features.values.size()) != features.n_mels * features.frames) {
        throw std::runtime_error("LFM2-Audio encoder features have an unexpected shape");
    }

    return impl_->encode(features);
}

}  // namespace engine::community_models::lfm2_audio
