#pragma once

#include "engine/framework/model_spec/package.h"

namespace engine::community_models::talkinghead {
struct ModelAssets {
    assets::ResourceBundle resources;
    io::json::Value config;
    std::shared_ptr<const assets::TensorSource> renderer, portrait_motion, eye, audio, lmdm;
};
std::shared_ptr<const ModelAssets> load_assets(const std::filesystem::path & path);
} // namespace engine::community_models::talkinghead
