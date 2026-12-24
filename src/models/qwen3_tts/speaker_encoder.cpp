#include "engine/models/qwen3_tts/speaker_encoder.h"

#include "engine/framework/audio/mel_spectrogram_frontend.h"

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::models::qwen3_tts {
namespace {

namespace ecapa = modules::ecapa_tdnn;

constexpr int64_t kSampleRate = 24000;
constexpr int64_t kFeatureDim = 128;
constexpr int64_t kNfft = 1024;
constexpr int64_t kHopLength = 256;
constexpr int64_t kWinLength = 1024;
}  // namespace

audio::AudioTensor compute_qwen3_speaker_mel(const runtime::AudioBuffer & audio, int threads) {
    engine::audio::MelSpectrogramFrontendConfig config;
    config.sample_rate = kSampleRate;
    config.n_fft = kNfft;
    config.hop_length = kHopLength;
    config.win_length = kWinLength;
    config.n_mels = kFeatureDim;
    config.mel_fmax = 12000.0f;
    // The Python reference takes sqrt(re^2 + im^2 + 1e-9) as the magnitude.
    config.magnitude_epsilon = 1.0e-9f;
    config.waveform_padding = engine::audio::MelWaveformPadding::ReflectOrRepeatSingleton;
    config.filterbank_projection = engine::audio::MelFilterbankProjection::DenseLongDouble;
    config.resample_mode = engine::audio::MelResampleMode::Linear;
    const auto frontend = engine::audio::get_cached_mel_spectrogram_frontend(config);
    auto features = frontend->extract_audio(
        audio.samples, audio.sample_rate, audio.channels,
        static_cast<size_t>(std::max(1, threads)));
    return {std::move(features.values), {1, features.mel_bins, features.frames}};
}

Qwen3TTSEcapaTdnnEncoderRuntime::Qwen3TTSEcapaTdnnEncoderRuntime(
    std::shared_ptr<const Qwen3TTSAssets> assets,
    core::ExecutionContext & execution_context,
    size_t graph_arena_bytes,
    assets::TensorStorageType conv_weight_storage_type)
    : execution_(execution_context) {
    if (assets == nullptr) {
        throw std::runtime_error("Qwen3 speaker encoder requires assets");
    }
    if (!assets->config.has_speaker_encoder) {
        throw std::runtime_error("Qwen3 speaker encoder requires a base model with speaker_encoder_config");
    }
    ecapa::EcapaConfig config;
    config.embedding_dim = assets->config.speaker_encoder.embedding_dim;
    embedding_dim_ = config.embedding_dim;
    ecapa::EcapaOptions options;
    options.prefix = "speaker_encoder.";
    options.label = "qwen3_tts.speaker_encoder";
    options.conv_type = conv_weight_storage_type;
    options.graph_context_bytes = graph_arena_bytes;
    encoder_ = std::make_unique<ecapa::EcapaRuntime>(*assets->model_weights, execution_, config, options);
}

Qwen3TTSEcapaTdnnEncoderRuntime::~Qwen3TTSEcapaTdnnEncoderRuntime() = default;

Qwen3SpeakerFeatures Qwen3TTSEcapaTdnnEncoderRuntime::extract_features(const runtime::AudioBuffer & audio) const {
    const int threads = std::max(1, execution_.config().threads);
    auto mel = compute_qwen3_speaker_mel(audio, threads);
    if (mel.shape.size() != 3 || mel.shape[1] != kFeatureDim) {
        throw std::runtime_error("Qwen3 speaker frontend produced invalid feature shape");
    }
    Qwen3SpeakerFeatures features;
    features.values = std::move(mel.values);
    features.mel_bins = mel.shape[1];
    features.frames = mel.shape[2];
    return features;
}

Qwen3SpeakerEmbedding Qwen3TTSEcapaTdnnEncoderRuntime::encode(const runtime::AudioBuffer & audio) const {
    return encode_features(extract_features(audio));
}

Qwen3SpeakerEmbedding Qwen3TTSEcapaTdnnEncoderRuntime::encode_features(const Qwen3SpeakerFeatures & extracted) const {
    if (extracted.mel_bins != kFeatureDim) throw std::invalid_argument("Invalid speaker mel dimension");
    Qwen3SpeakerEmbedding embedding;
    embedding.values = encoder_->embed_features(extracted.values, extracted.frames);
    embedding.dims = embedding_dim_;
    return embedding;
}

}  // namespace engine::models::qwen3_tts
