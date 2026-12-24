#include "engine/community_models/vieneu_v3_turbo/speaker_encoder.h"

#include "engine/framework/audio/mel_spectrogram_frontend.h"

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::models::vieneu_v3_turbo {
namespace {

namespace ecapa = modules::ecapa_tdnn;

constexpr int64_t kSampleRate = 24000;
constexpr int64_t kFeatureDim = 128;
constexpr int64_t kNfft = 1024;
constexpr int64_t kHopLength = 256;
constexpr int64_t kWinLength = 1024;
}  // namespace

audio::AudioTensor compute_vieneu_speaker_mel(const runtime::AudioBuffer & audio, int threads) {
    engine::audio::MelSpectrogramFrontendConfig config;
    config.sample_rate = kSampleRate;
    config.n_fft = kNfft;
    config.hop_length = kHopLength;
    config.win_length = kWinLength;
    config.n_mels = kFeatureDim;
    config.mel_fmax = 12000.0f;
    config.waveform_padding = engine::audio::MelWaveformPadding::ReflectOrRepeatSingleton;
    config.filterbank_projection = engine::audio::MelFilterbankProjection::DenseLongDouble;
    config.resample_mode = engine::audio::MelResampleMode::Linear;
    const auto frontend = engine::audio::get_cached_mel_spectrogram_frontend(config);
    auto features = frontend->extract_audio(
        audio.samples, audio.sample_rate, audio.channels,
        static_cast<size_t>(std::max(1, threads)));
    return {std::move(features.values), {1, features.mel_bins, features.frames}};
}

VieNeuSpeakerEncoderRuntime::VieNeuSpeakerEncoderRuntime(
    std::shared_ptr<const VieNeuTTSAssets> assets,
    core::ExecutionContext & execution_context,
    size_t graph_arena_bytes,
    assets::TensorStorageType conv_weight_storage_type)
    : execution_(execution_context) {
    if (assets == nullptr) {
        throw std::runtime_error("VieNeu-TTS speaker encoder requires assets");
    }
    if (!assets->config.has_speaker_encoder) {
        throw std::runtime_error("VieNeu-TTS speaker encoder requires a base model with speaker_encoder_config");
    }
    ecapa::EcapaConfig config;
    config.embedding_dim = assets->config.speaker_encoder.embedding_dim;
    embedding_dim_ = config.embedding_dim;
    ecapa::EcapaOptions options;
    options.prefix = "speaker_encoder.";
    options.label = "vieneu_v3_turbo.speaker_encoder";
    options.conv_type = conv_weight_storage_type;
    options.graph_context_bytes = graph_arena_bytes;
    encoder_ = std::make_unique<ecapa::EcapaRuntime>(*assets->model_weights, execution_, config, options);
}

VieNeuSpeakerEncoderRuntime::~VieNeuSpeakerEncoderRuntime() = default;

VieNeuSpeakerFeatures VieNeuSpeakerEncoderRuntime::extract_features(const runtime::AudioBuffer & audio) const {
    const int threads = std::max(1, execution_.config().threads);
    auto mel = compute_vieneu_speaker_mel(audio, threads);
    if (mel.shape.size() != 3 || mel.shape[1] != kFeatureDim) {
        throw std::runtime_error("VieNeu-TTS speaker frontend produced invalid feature shape");
    }
    VieNeuSpeakerFeatures features;
    features.values = std::move(mel.values);
    features.mel_bins = mel.shape[1];
    features.frames = mel.shape[2];
    return features;
}

VieNeuSpeakerEmbedding VieNeuSpeakerEncoderRuntime::encode(const runtime::AudioBuffer & audio) const {
    return encode_features(extract_features(audio));
}

VieNeuSpeakerEmbedding VieNeuSpeakerEncoderRuntime::encode_features(const VieNeuSpeakerFeatures & extracted) const {
    if (extracted.mel_bins != kFeatureDim) throw std::invalid_argument("Invalid speaker mel dimension");
    VieNeuSpeakerEmbedding embedding;
    embedding.values = encoder_->embed_features(extracted.values, extracted.frames);
    embedding.dims = embedding_dim_;
    return embedding;
}

}  // namespace engine::models::vieneu_v3_turbo
