#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"

#include <array>
#include <memory>
#include <vector>

namespace engine::community_models::talkinghead {

// ConvNeXtV2-tiny motion extractor with the upstream CPU autocast-F16
// arithmetic boundaries, including custom channels-first LN overflow.
// Source is the portrait_motion bank, retaining motion.detector.* names.
// Execution and its backend must outlive this session-owned, serialized runtime.
class ConvNeXtMotionRuntime {
public:
    ConvNeXtMotionRuntime(const assets::TensorSource & source, core::ExecutionContext & execution);
    ~ConvNeXtMotionRuntime();
    ConvNeXtMotionRuntime(const ConvNeXtMotionRuntime &) = delete;
    ConvNeXtMotionRuntime & operator=(const ConvNeXtMotionRuntime &) = delete;

    // One planar RGB [3,256,256] image in [0,1]. Returned F32 vectors contain
    // the upstream F16 values: pitch, yaw, roll, t, exp, scale, kp.
    std::array<std::vector<float>, 7> extract(const std::vector<float> & rgb);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::community_models::talkinghead
