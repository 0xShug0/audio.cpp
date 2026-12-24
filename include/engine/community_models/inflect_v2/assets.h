#pragma once

#include "engine/framework/modules/speech_decoders/vits_runtime.h"

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/assets/tensor_source.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace engine::models::inflect_v2 {

struct InflectV2Config : modules::VitsConfig {
    int64_t hop_length = 256;
    std::string variant;
};

struct InflectV2Assets {
    assets::ResourceBundle resources;
    InflectV2Config config;
    std::shared_ptr<const assets::TensorSource> weights;
};

std::shared_ptr<const InflectV2Assets> load_inflect_v2_assets(
    const std::filesystem::path & model_path);

}  // namespace engine::models::inflect_v2
