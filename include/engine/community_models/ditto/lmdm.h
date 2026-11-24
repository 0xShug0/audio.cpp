#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/io/json.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace engine::community_models::ditto {
struct LmdmConfig {
    int64_t frames = 80, motion_dim = 265, hidden_size = 512;
    int64_t intermediate_size = 1024, heads = 8, layers = 8, audio_dim = 1103;
    int64_t time_steps = 1000;
    static LmdmConfig from_json(const io::json::Value & value);
};
class LmdmRuntime {
    public:
    LmdmRuntime(const assets::TensorSource & source, core::ExecutionContext & execution, LmdmConfig config);
    ~LmdmRuntime();
    std::vector<float> predict(const std::vector<float> & noise, const std::vector<float> & initial,
                               const std::vector<float> & audio, float time, float guidance);
    std::vector<float> sample_ddim(const std::vector<float> & noise, const std::vector<float> & initial,
                                   const std::vector<float> & audio, const std::vector<float> & step_noise, int steps,
                                   float guidance);

    private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace engine::community_models::ditto
