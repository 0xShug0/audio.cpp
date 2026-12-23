#pragma once

#include "engine/community_models/zonos3_small/assets.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"

#include <memory>
#include <vector>

namespace engine::models::zonos3::small {

// The checkpoint's wave encoder (zonos3/wave_encoder.py): mono 44.1 kHz audio -> latents at 15 Hz, the context
// representation of voice references and user audio. The clip is resampled to the internal rate with one silent
// frame before it and two after, cut into patches and run through stages of banded local attention, each ending in a
// merge of consecutive tokens. Every clip is encoded whole, without peak normalization.
class WaveEncoder {
public:
    WaveEncoder(std::shared_ptr<const assets::TensorSource> source, const WaveEncoderHparams & hparams,
                core::ExecutionContext & execution);
    ~WaveEncoder();
    WaveEncoder(const WaveEncoder &) = delete;
    WaveEncoder & operator=(const WaveEncoder &) = delete;

    // Row-major latents [ceil(samples / frame_samples)][latent_dim]; empty input gives no frames.
    std::vector<float> encode(const std::vector<float> & samples_44k);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::models::zonos3::small
