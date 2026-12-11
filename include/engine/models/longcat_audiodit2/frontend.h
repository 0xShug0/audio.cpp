#pragma once
#include "engine/models/longcat_audiodit2/assets.h"
#include "engine/framework/core/execution_context.h"
#include <string_view>
namespace engine::models::longcat_audiodit2 {
std::string normalize_text(const std::string &text, bool text_normalization = false,
                           std::string_view language = "auto");
double estimate_seconds(const std::string &text);
class Frontend {
  public:
    Frontend(core::ExecutionContext &, std::shared_ptr<const Assets>, assets::TensorStorageType);
    ~Frontend();
    std::vector<float> encode(const std::string &text);
    const std::vector<int32_t> &tokens() const;

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace engine::models::longcat_audiodit2
