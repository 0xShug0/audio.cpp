#pragma once

#include "engine/community_models/deformer/assets.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"

#include <memory>
#include <vector>

namespace engine::models::deformer {

// Runs the DeFormer network on one native window (Config::segment_samples, 4 s at 44.1 kHz).
// The STFT and iSTFT run on the host; the band-split encoder, De-Mix bottleneck and the
// shared per-slot decoder run as one prepared graph on the session backend.
class Runtime {
public:
    Runtime(std::shared_ptr<const Assets> assets, core::ExecutionContext & execution,
            assets::TensorStorageType matrix_storage);
    ~Runtime();
    // planar [channels, segment_samples] -> planar [slots, channels, segment_samples]
    std::vector<float> separate_window(const std::vector<float> & planar);
    size_t workspace_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::models::deformer
