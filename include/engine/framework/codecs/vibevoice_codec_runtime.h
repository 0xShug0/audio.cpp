#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/io/json.h"
#include "engine/framework/runtime/session.h"
#include "engine/framework/sampling/torch_random.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace engine::codecs {

struct VibeVoiceTokenizerConfig {
    int64_t channels = 1;
    bool causal = true;
    int64_t vae_dim = 0;
    float fix_std = 0.0F;
    std::string std_dist_type;
    std::string mixer_layer;
    std::string conv_norm;
    std::string pad_mode;
    bool disable_last_norm = true;
    std::string layernorm;
    float layernorm_eps = 1.0e-5F;
    bool layernorm_elementwise_affine = true;
    bool conv_bias = true;
    float layer_scale_init_value = 1.0e-6F;
    float weight_init_value = 1.0e-2F;
    int64_t encoder_n_filters = 0;
    std::vector<int64_t> encoder_ratios;
    std::vector<int64_t> encoder_depths;
    int64_t decoder_n_filters = 0;
    std::vector<int64_t> decoder_ratios;
    std::vector<int64_t> decoder_depths;
};

VibeVoiceTokenizerConfig parse_vibevoice_tokenizer_config(const io::json::Value & value, const char * label);

struct VibeVoiceTokenizerLatents {
    std::vector<float> values;
    int64_t frames = 0;
    int64_t dim = 0;
};

struct VibeVoiceAcousticLatentSample {
    std::vector<VibeVoiceTokenizerLatents> latents;
    std::vector<float> std_values;
    uint64_t next_rng_index = 0;
};

struct VibeVoiceTokenizerStreamingState {
    std::vector<std::vector<float>> caches;
    void reset();
    void set_to_zero();
};

struct VibeVoicePromptNormalization {
    float target_db_fs;
    float eps;
};

struct VibeVoiceCodecConfig {
    VibeVoiceTokenizerConfig acoustic;
    std::optional<VibeVoiceTokenizerConfig> semantic;
    std::optional<VibeVoicePromptNormalization> prompt_normalization;
    std::string encoder_prefix = "model.acoustic_tokenizer.encoder";
    // Encoder-only users omit decoder weights by setting this to nullopt.
    std::optional<std::string> decoder_prefix = "model.acoustic_tokenizer.decoder";
};

struct VibeVoiceCodecRuntimeOptions {
    assets::TensorStorageType weight_storage_type = assets::TensorStorageType::Native;
    size_t weight_context_bytes = 8ull << 20;
};

// The execution context outlives the runtime. Graphs are reused serially;
// each independent stream supplies its own convolution state.
class VibeVoiceCodecRuntime final {
public:
    VibeVoiceCodecRuntime(const assets::TensorSource & source, core::ExecutionContext & execution,
        VibeVoiceCodecConfig config, VibeVoiceCodecRuntimeOptions options = {});
    ~VibeVoiceCodecRuntime();

    VibeVoiceTokenizerLatents encode_acoustic(const runtime::AudioBuffer & audio) const;
    std::vector<VibeVoiceTokenizerLatents> encode_acoustic_batch(
        const std::vector<runtime::AudioBuffer> & audio) const;
    VibeVoiceTokenizerLatents encode_semantic(const runtime::AudioBuffer & audio) const;
    runtime::AudioBuffer decode_acoustic(const VibeVoiceTokenizerLatents & latents) const;
    VibeVoiceTokenizerLatents encode_acoustic_streaming(
        const runtime::AudioBuffer & audio,
        VibeVoiceTokenizerStreamingState & state,
        bool is_final_chunk) const;
    VibeVoiceTokenizerLatents encode_semantic_streaming(
        const runtime::AudioBuffer & audio,
        VibeVoiceTokenizerStreamingState & state,
        bool is_final_chunk) const;
    std::vector<VibeVoiceTokenizerLatents> encode_semantic_streaming_batch(
        const std::vector<runtime::AudioBuffer> & audio,
        const std::vector<VibeVoiceTokenizerStreamingState *> & states) const;
    runtime::AudioBuffer decode_acoustic_streaming(
        const VibeVoiceTokenizerLatents & latents,
        VibeVoiceTokenizerStreamingState & state) const;
    std::vector<runtime::AudioBuffer> decode_acoustic_streaming_batch(
        const std::vector<VibeVoiceTokenizerLatents> & latents,
        const std::vector<VibeVoiceTokenizerStreamingState *> & states) const;
    // Release offline encoders without disturbing live streams.
    void release_offline_encoder_graphs() const;
    // Release all graphs. Weights and caller-owned stream state survive.
    void release_runtime_graphs() const;
    size_t cached_graph_count() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

VibeVoiceAcousticLatentSample sample_vibevoice_acoustic_latents_gaussian(
    const std::vector<VibeVoiceTokenizerLatents> & means,
    float fixed_std,
    uint64_t seed,
    uint64_t start_rng_index,
    sampling::TorchRandnPrecision precision,
    const sampling::TorchCudaSamplingPolicy * cuda_policy = nullptr,
    const std::vector<float> * prompt_noise_values = nullptr);

VibeVoiceTokenizerLatents scale_vibevoice_acoustic_latents_for_connector(
    const VibeVoiceTokenizerLatents & latents,
    float speech_scaling_factor,
    float speech_bias_factor);

VibeVoiceTokenizerLatents unscale_vibevoice_acoustic_latents_for_decoder(
    const VibeVoiceTokenizerLatents & latents,
    float speech_scaling_factor,
    float speech_bias_factor);

}  // namespace engine::codecs
