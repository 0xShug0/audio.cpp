#pragma once
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include <memory>
#include <vector>

namespace engine::models::yingmusic_singer_plus {
class ConditioningEncoder {
public:
    ConditioningEncoder(core::ExecutionContext &, const assets::TensorSource &, assets::TensorStorageType);
    ~ConditioningEncoder();
    // Raw teacher logits are interpolated, sigmoid-transformed and rhythm-masked
    // before projection. Returns branch-major T,704 rows, positive first.
    std::vector<float> encode(const std::vector<int32_t> & tokens,
        const std::vector<float> & reference, const std::vector<float> & melody,
        int64_t frames, int64_t reference_frames, bool classifier_free);
private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
}
