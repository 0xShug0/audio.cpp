#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include <memory>
#include <vector>

namespace engine::models::yingmusic_singer_plus {

// Session-owned DiT and device Euler loop. Static conditions use branch-major
// B,T,704 rows: reference latent, text features, projected melody. Latents are T,64.
class Denoiser {
public:
    Denoiser(core::ExecutionContext & execution, const assets::TensorSource & source,
             assets::TensorStorageType storage);
    ~Denoiser();
    std::vector<float> sample(const std::vector<float> & conditions, int64_t frames,
        const std::vector<float> & noise, const std::vector<float> & schedule, float guidance);
private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace engine::models::yingmusic_singer_plus
