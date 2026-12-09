#pragma once

#include "engine/framework/assets/resource_bundle.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace engine::models::magenta_realtime_3 {

struct MagentaConfig {
    std::string variant;
    float temporal_dropout_rate = 0.999F;
    float temporal_dropout_alpha = 0.9F;
    int64_t encoder_layers = 0;
    int64_t encoder_dim = 0;
    int64_t encoder_heads = 0;
    int64_t encoder_ffn_dim = 0;
    int64_t encoder_window = 50;
    int64_t temporal_window = 50;
    int64_t cross_window = 50;
    int64_t temporal_layers = 0;
    int64_t temporal_dim = 0;
    int64_t temporal_heads = 0;
    int64_t temporal_ffn_dim = 0;
    int64_t condition_dim = 0;
    int64_t window = 0;
    int64_t depth_dim = 0;
    int64_t depth_heads = 0;
    int64_t depth_layers = 0;
    int64_t depth_ffn_dim = 0;
};

struct MagentaAssets {
    MagentaConfig config;
    engine::assets::ResourceBundle resources;
    std::shared_ptr<const engine::assets::TensorSource> weights;
};

std::shared_ptr<const MagentaAssets> load_magenta_realtime_3_assets(const std::filesystem::path & path);

}  // namespace engine::models::magenta_realtime_3
