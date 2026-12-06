#pragma once
#include "engine/framework/codecs/oobleck_audio_vae_runtime.h"
#include "engine/framework/sampling/torch_random.h"

namespace engine::models::yingmusic_singer_plus {
struct EncodedAudio {
    std::vector<float> mono;
    std::vector<float> latents; // Time-major T,64.
    int64_t frames = 0;
};

class AudioCodec {
public:
    AudioCodec(std::shared_ptr<const assets::TensorSource>, core::ExecutionContext &,
        assets::TensorStorageType);
    EncodedAudio encode(const runtime::AudioBuffer &, double silence_seconds,
        uint64_t seed, uint64_t & noise_offset);
    runtime::AudioBuffer decode(const std::vector<float> & latents, int64_t frames);
private:
    codecs::OobleckAudioVaeRuntime codec_;
    sampling::TorchCudaSamplingPolicy sampling_;
};
}
