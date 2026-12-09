#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"

#include <array>
#include <memory>
#include <vector>

namespace engine::codecs {

class SpectroStreamCodecRuntime {
public:
    SpectroStreamCodecRuntime(core::ExecutionContext & execution, std::shared_ptr<const assets::TensorSource> weights);
    ~SpectroStreamCodecRuntime();

    void reset();
    // Incremental interleaved 48 kHz stereo. Buffers incomplete 1920-sample
    // blocks per channel; emits one frame of eight local [0,1024) RVQ codes
    // per complete block. The first emitted frame is the upstream step-mode
    // priming frame (one codec frame of encoder latency). No implicit flush.
    std::vector<std::array<int32_t, 8>> encode(const std::vector<float> & stereo);
    static constexpr int sample_rate = 48000;
    static constexpr int samples_per_frame = 1920;
    static constexpr int encoder_latency_frames = 1;
    // At most four consecutive 25 Hz frames, returning interleaved 48 kHz stereo.
    std::vector<float> decode(const std::vector<std::array<int32_t, 12>> & codes);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::codecs
