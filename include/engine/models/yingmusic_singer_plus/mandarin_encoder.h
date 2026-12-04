#pragma once
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include <memory>
#include <vector>

namespace engine::models::yingmusic_singer_plus {
// Upstream six-layer BERT polyphone classifier. Input includes CLS; output
// contains 391 pronunciation logits for each following character.
class MandarinEncoder {
public:
    MandarinEncoder(core::ExecutionContext &, const assets::TensorSource &);
    ~MandarinEncoder();
    std::vector<float> encode(const std::vector<int32_t> & tokens);
private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
}
