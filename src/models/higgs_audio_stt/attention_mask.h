#pragma once

#include <cstdint>
#include <vector>

namespace engine::models::higgs_audio_stt {

std::vector<float> attention_mask_values(
    int64_t batch,
    int64_t tokens,
    const std::vector<int32_t> & feature_mask);

}
