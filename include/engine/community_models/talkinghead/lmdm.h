#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/io/json.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace engine::community_models::talkinghead {
struct LmdmConfig {
    int64_t frames = 80, motion_dim = 265, hidden_size = 512;
    int64_t intermediate_size = 1024, heads = 8, layers = 2, audio_dim = 1103;
    static LmdmConfig from_json(const io::json::Value & value);
};
class LmdmRuntime {
    public:
    LmdmRuntime(const assets::TensorSource & source, core::ExecutionContext & execution, LmdmConfig config);
    ~LmdmRuntime();
    std::vector<float> predict(const std::vector<float> & noise, const std::vector<float> & initial,
                               const std::vector<float> & audio, float time = 999.f);

    private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace engine::community_models::talkinghead
