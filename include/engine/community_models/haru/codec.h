#pragma once

#include "engine/framework/codecs/vibevoice_codec_runtime.h"

namespace engine::community_models::haru {

struct PackageAssets;

struct CodecConfig {
    int64_t frame_samples;
    int64_t latent_dim;
    int64_t base_channels;
    std::vector<int64_t> ratios;
    std::vector<int64_t> encoder_depths;
    std::vector<int64_t> decoder_depths;
    float norm_epsilon;
    float latent_std;
};

struct CodecState {
    codecs::VibeVoiceTokenizerStreamingState encoder;
    codecs::VibeVoiceTokenizerStreamingState decoder;
};

class Codec {
public:
    Codec(const PackageAssets & package, core::ExecutionContext & execution, assets::TensorStorageType storage);

    std::vector<float> encode(std::vector<float> mono_24k, CodecState & state, bool final = false);
    runtime::AudioBuffer decode(const std::vector<float> & latents, CodecState & state);

private:
    CodecConfig config_;
    codecs::VibeVoiceCodecRuntime acoustic_;
};

}  // namespace engine::community_models::haru
