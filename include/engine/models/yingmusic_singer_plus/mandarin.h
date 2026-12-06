#pragma once
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include <filesystem>
#include <memory>
#include <string>

namespace engine::models::yingmusic_singer_plus {
class MandarinFrontend {
public:
    MandarinFrontend(core::ExecutionContext &, const assets::TensorSource &, const std::filesystem::path & resources);
    ~MandarinFrontend();
    std::string phonemize(const std::string & text);
private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
}
