#pragma once

#include "engine/community_models/pokka_tts/assets.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace engine::community_models::pokka_tts {

// Pokka's causal Vocos, decoded offline: the ConvNeXt graph runs on the
// execution backend and the log-magnitude/phase iSTFT runs on the host.
// Offline decoding equals the streaming decoder with zero right context.
class Vocoder {
public:
    Vocoder(std::shared_ptr<const PokkaAssets> assets, core::ExecutionContext & execution,
            assets::TensorStorageType storage_type);
    ~Vocoder();
    Vocoder(const Vocoder &) = delete;
    Vocoder & operator=(const Vocoder &) = delete;

    // latents: [frames, latent_dim], denormalized. Returns frames * upsample * hop samples.
    std::vector<float> decode(const std::vector<float> & latents);
    // Spectral head output [frames * upsample, n_fft + 2] of the last decode, for parity checks.
    const std::vector<float> & last_spectrum() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::community_models::pokka_tts
