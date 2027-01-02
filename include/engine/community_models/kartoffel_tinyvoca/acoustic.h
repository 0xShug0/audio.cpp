#pragma once

#include "engine/community_models/kartoffel_tinyvoca/assets.h"
#include "engine/framework/core/execution_context.h"
#include <cstdint>
#include <memory>
#include <vector>

namespace engine::community_models::kartoffel_tinyvoca {

struct AcousticOutput {
    std::vector<float> style;    // [dim]
    std::vector<int32_t> dur;    // [T_tok]
    std::vector<float> mel;      // [T_frame, 80] (denormalized: * 5.0 - 5.0)
    std::vector<float> f0;       // [T_frame] (Hz, clamped to [f0_min, f0_max])
    std::vector<float> uv_soft;  // [T_frame] (sigmoid(prosody[..., 1]))
    int32_t num_frames = 0;
};

class AcousticEngine {
public:
    AcousticEngine(const ModelAssets & assets, core::ExecutionContext & ctx);
    ~AcousticEngine();

    AcousticEngine(const AcousticEngine &) = delete;
    AcousticEngine & operator=(const AcousticEngine &) = delete;

    AcousticOutput run(
        const std::vector<int32_t> & tokens,
        const std::vector<int32_t> & stress,
        int32_t speaker_id,
        int32_t emotion_id,
        float emotion_scale,
        int32_t flow_steps,
        uint32_t seed);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace engine::community_models::kartoffel_tinyvoca
