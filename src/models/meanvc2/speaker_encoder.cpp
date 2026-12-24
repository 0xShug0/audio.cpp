#include "engine/models/meanvc2/speaker_encoder.h"

#include "engine/models/meanvc2/audio_pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace engine::models::meanvc2 {
namespace {

namespace ecapa = engine::modules::ecapa_tdnn;

constexpr int64_t kWavlmHiddenSize = 1024;
constexpr int64_t kWavlmLayers = 24;
constexpr int64_t kEcapaEmbeddingDims = 256;
constexpr float kStatsEps = 1.0e-9F;

engine::modules::WavlmEncoderConfig meanvc2_wavlm_config(
    engine::assets::TensorStorageType weight_storage_type) {
    engine::modules::WavlmEncoderConfig config;
    config.hidden_size = kWavlmHiddenSize;
    config.intermediate_size = 4096;
    config.num_hidden_layers = kWavlmLayers;
    config.output_hidden_layer = kWavlmLayers;
    config.num_attention_heads = 16;
    config.num_buckets = 320;
    config.max_distance = 800;
    config.num_conv_pos_embeddings = 128;
    config.num_conv_pos_embedding_groups = 16;
    config.layer_norm_eps = 1.0e-5F;
    config.normalize_input = true;
    config.conv_feature_layer_norm = true;
    config.transformer_layer_norm_first = true;
    config.weight_storage_type = weight_storage_type;
    return config;
}

std::vector<float> softmax_feature_weights(const std::vector<float> & raw) {
    if (raw.size() != static_cast<size_t>(kWavlmLayers + 1)) {
        throw std::runtime_error("MeanVC2 speaker feature_weight shape mismatch");
    }
    const float max_value = *std::max_element(raw.begin(), raw.end());
    std::vector<float> out(raw.size(), 0.0F);
    double sum = 0.0;
    for (size_t i = 0; i < raw.size(); ++i) {
        out[i] = std::exp(raw[i] - max_value);
        sum += out[i];
    }
    if (sum <= 0.0) {
        throw std::runtime_error("MeanVC2 speaker feature_weight softmax underflow");
    }
    const float inv_sum = static_cast<float>(1.0 / sum);
    for (float & value : out) {
        value *= inv_sum;
    }
    return out;
}

void instance_norm_channels_first(std::vector<float> & values, int64_t frames, int64_t dims) {
    if (frames <= 0 || dims <= 0 || static_cast<int64_t>(values.size()) != frames * dims) {
        throw std::runtime_error("MeanVC2 speaker features require a valid [frames, dims] tensor");
    }
    for (int64_t dim = 0; dim < dims; ++dim) {
        double mean = 0.0;
        for (int64_t frame = 0; frame < frames; ++frame) {
            mean += values[static_cast<size_t>(frame * dims + dim)];
        }
        mean /= static_cast<double>(frames);
        double variance = 0.0;
        for (int64_t frame = 0; frame < frames; ++frame) {
            const double centered = static_cast<double>(values[static_cast<size_t>(frame * dims + dim)]) - mean;
            variance += centered * centered;
        }
        variance /= static_cast<double>(frames);
        const float inv_std = 1.0F / std::sqrt(static_cast<float>(variance) + 1.0e-5F);
        for (int64_t frame = 0; frame < frames; ++frame) {
            float & value = values[static_cast<size_t>(frame * dims + dim)];
            value = (value - static_cast<float>(mean)) * inv_std;
        }
    }
}

}  // namespace

MeanVC2WavlmEcapaEncoderRuntime::MeanVC2WavlmEcapaEncoderRuntime(
    std::shared_ptr<const engine::assets::TensorSource> wavlm_source,
    std::shared_ptr<const engine::assets::TensorSource> ecapa_source,
    engine::core::ExecutionContext & execution_context,
    engine::assets::TensorStorageType weight_storage_type) {
    if (wavlm_source == nullptr || ecapa_source == nullptr) {
        throw std::runtime_error("MeanVC2 speaker encoder requires WavLM and ECAPA tensor sources");
    }
    wavlm_ = engine::modules::WavlmEncoderComponent::load_from_tensor_source(
        *wavlm_source,
        execution_context.config(),
        meanvc2_wavlm_config(weight_storage_type));
    feature_weights_ = softmax_feature_weights(ecapa_source->require_f32("feature_weight", {kWavlmLayers + 1}));
    ecapa::EcapaConfig config;
    config.feature_dim = kWavlmHiddenSize;
    config.embedding_dim = kEcapaEmbeddingDims;
    config.stats_eps = kStatsEps;
    config.pooling = ecapa::Pooling::Simple;
    ecapa::EcapaOptions options;
    options.layout = ecapa::CheckpointLayout::NamedLayers;
    options.conv_type = weight_storage_type;
    ecapa_ = std::make_unique<ecapa::EcapaRuntime>(*ecapa_source, execution_context, config, options);
    wavlm_source->release_storage();
}

MeanVC2WavlmEcapaEncoderRuntime::~MeanVC2WavlmEcapaEncoderRuntime() = default;

MeanVC2SpeakerFeatures MeanVC2WavlmEcapaEncoderRuntime::extract_features(const runtime::AudioBuffer & audio) const {
    const auto prepared = prepare_meanvc2_audio_16k(audio);
    std::vector<int64_t> output_layers;
    output_layers.reserve(static_cast<size_t>(kWavlmLayers + 1));
    for (int64_t layer = 0; layer <= kWavlmLayers; ++layer) {
        output_layers.push_back(layer);
    }
    const auto layers = wavlm_.encode_layers(
        prepared.mono_16k,
        1,
        static_cast<int64_t>(prepared.mono_16k.size()),
        output_layers);
    if (layers.batch != 1 || layers.tokens <= 0 || layers.hidden_size != kWavlmHiddenSize ||
        layers.hidden_states.size() != static_cast<size_t>(kWavlmLayers + 1)) {
        throw std::runtime_error("MeanVC2 speaker WavLM output shape mismatch");
    }

    MeanVC2SpeakerFeatures out;
    out.frames = layers.tokens;
    out.dims = layers.hidden_size;
    out.values.assign(static_cast<size_t>(out.frames * out.dims), 0.0F);
    for (size_t layer = 0; layer < layers.hidden_states.size(); ++layer) {
        const auto & values = layers.hidden_states[layer];
        if (values.size() != out.values.size()) {
            throw std::runtime_error("MeanVC2 speaker WavLM layer size mismatch");
        }
        const float weight = feature_weights_[layer];
        for (size_t i = 0; i < out.values.size(); ++i) {
            out.values[i] += values[i] * weight;
        }
    }
    instance_norm_channels_first(out.values, out.frames, out.dims);
    return out;
}

std::vector<float> MeanVC2WavlmEcapaEncoderRuntime::embed(const runtime::AudioBuffer & audio) const {
    if (ecapa_ == nullptr) {
        throw std::runtime_error("MeanVC2 speaker encoder is not initialized");
    }
    const auto features = extract_features(audio);
    if (features.dims != kWavlmHiddenSize) {
        throw std::runtime_error("MeanVC2 speaker feature dimension mismatch");
    }
    return ecapa_->embed_features(features.values, features.frames, ecapa::FeatureLayout::TimeFirst);
}

}  // namespace engine::models::meanvc2
