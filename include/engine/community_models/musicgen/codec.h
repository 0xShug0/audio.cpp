#pragma once

#include "engine/community_models/musicgen/assets.h"
#include "engine/framework/runtime/session.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace engine::community_models::musicgen {

// EnCodec 32 kHz decoder: host RVQ lookup-sum followed by the SEANet decoder
// (input conv, 2-layer LSTM bottleneck with residual skip, ELU + transposed-conv
// upsampling stages with residual blocks, output conv). Decoder only; the encoder
// is not needed for text-to-music generation.
class EncodecDecoderRuntime {
public:
    EncodecDecoderRuntime(const MusicGenAssets & assets, core::ExecutionContext & execution);
    ~EncodecDecoderRuntime();

    // codes are [n_q][frames]; returns mono audio at the checkpoint sample rate.
    runtime::AudioBuffer decode(const std::vector<int32_t> & codes, int64_t frames);
    void release_graphs();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace engine::community_models::musicgen
