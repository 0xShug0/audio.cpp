#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include <memory>
#include <vector>

namespace engine::community_models::ditto {
class AneRenderer {
  public:
    AneRenderer(const assets::TensorSource & weights, core::ExecutionContext & execution);
    ~AneRenderer();
    void set_source(const std::vector<float> & appearance, const std::vector<float> & points);
    std::vector<float> render_frame(const std::vector<float> & points);
  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace engine::community_models::ditto
