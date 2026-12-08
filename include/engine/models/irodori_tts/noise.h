#pragma once

#include "engine/framework/core/backend.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace engine::models::irodori_tts {

// Initial latent of the RF and MeanFlow samplers. The Python runtime draws it
// with a generator on the model device, so the values follow the backend:
// - CPU: bit for bit the float32 torch.randn of a CPU generator seeded with
//   `seed`. `count` must be at least 16.
// - otherwise: the framework's reproduction of the torch CUDA generator.
std::vector<float> generate_irodori_initial_noise(size_t count, uint32_t seed, core::BackendType backend_type);

}  // namespace engine::models::irodori_tts
