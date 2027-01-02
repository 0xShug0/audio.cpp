#pragma once

#include "engine/community_models/kartoffel_tinyvoca/assets.h"
#include "engine/framework/core/execution_context.h"
#include <cstdint>
#include <memory>
#include <vector>

namespace engine::community_models::kartoffel_tinyvoca {

class Vocoder {
public:
    Vocoder(const ModelAssets & assets, core::ExecutionContext & ctx);
    ~Vocoder();

    Vocoder(const Vocoder &) = delete;
    Vocoder & operator=(const Vocoder &) = delete;

    std::vector<float> run(
        const std::vector<float> & mel,      // [T_frame, 80]
        const std::vector<float> & f0,       // [T_frame]
        const std::vector<float> & uv_soft,  // [T_frame]
        int32_t num_frames,
        uint32_t seed,
        bool normalize);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace engine::community_models::kartoffel_tinyvoca
