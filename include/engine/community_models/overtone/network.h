#pragma once

#include "engine/community_models/overtone/config.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>
#include <string>

namespace engine::models::overtone {

// The Overtone denoiser: one flow step of the 2D Conv U-Net with Axial DiT
// bottleneck. Predicts x1_0 = net(x, y, t) for spectra of `frames` STFT frames.
class Network {
public:
    Network(Config config, const assets::TensorSource & source, core::ExecutionContext & execution,
        assets::TensorStorageType weight_storage);
    ~Network();

    Network(const Network &) = delete;
    Network & operator=(const Network &) = delete;

    const Config & config() const noexcept;

    // x, y and out are [4][1024][frames] planar float; t is the flow time.
    // Chunks of one render share a frame count, so one graph is kept; a
    // different frame count rebuilds it.
    void run(int64_t frames, const float * x, const float * y, float t, float * out);

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace engine::models::overtone