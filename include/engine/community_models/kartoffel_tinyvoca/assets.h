#pragma once

#include "engine/community_models/kartoffel_tinyvoca/config.h"
#include "engine/framework/assets/model_package.h"
#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/assets/tensor_source.h"
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>

namespace engine::community_models::kartoffel_tinyvoca {

struct ModelAssets {
    ModelConfig config;
    std::unordered_map<std::string, int32_t> speaker_to_id;
    std::unordered_map<std::string, int32_t> emotion_to_id;
    std::shared_ptr<const assets::TensorSource> weights;
    assets::ResourceBundle resources;
};

std::shared_ptr<const ModelAssets> load_assets(const std::filesystem::path & path);

} // namespace engine::community_models::kartoffel_tinyvoca
