#pragma once
#include "engine/models/longcat_audiodit2/assets.h"
#include "engine/framework/core/execution_context.h"
namespace engine::models::longcat_audiodit2 {
class Denoiser {
  public:
    Denoiser(core::ExecutionContext &, std::shared_ptr<const Assets>, assets::TensorStorageType);
    ~Denoiser();
    void prepare(const std::vector<float> &text, int64_t text_tokens, const std::vector<float> &reference,
                 int64_t frames);
    std::vector<float> predict(const std::vector<float> &latent, float timestep);

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace engine::models::longcat_audiodit2
