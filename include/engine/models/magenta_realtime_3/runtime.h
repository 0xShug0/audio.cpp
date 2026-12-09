#pragma once

#include "engine/models/magenta_realtime_3/assets.h"
#include "engine/framework/core/execution_context.h"

#include <array>
#include <cstdint>
#include <memory>

namespace engine::models::magenta_realtime_3 {

struct SamplingOptions {
    float temperature = 1.0F;
    int top_k = 30;
    uint32_t seed = 0;
};

// One session owns the fixed-shape encoder, temporal and depth graph and its
// rolling self/cross-attention state. Inputs and returned codes use raw RVQ IDs.
class AccompanimentRuntime {
public:
    AccompanimentRuntime(core::ExecutionContext & execution,
                         std::shared_ptr<const MagentaAssets> assets,
                         engine::assets::TensorStorageType storage);
    ~AccompanimentRuntime();
    void reset(const SamplingOptions & options);
    std::array<int32_t, 12> step(const std::array<int32_t, 12> & style,
                               const std::array<int32_t, 8> & audio,
                               const std::array<int32_t, 4> & controls);
private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::models::magenta_realtime_3
