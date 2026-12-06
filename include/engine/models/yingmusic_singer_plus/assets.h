#pragma once
#include "engine/framework/assets/resource_bundle.h"
#include <memory>

namespace engine::models::yingmusic_singer_plus {
struct SingerAssets {
    assets::ResourceBundle resources;
    std::shared_ptr<const assets::TensorSource> weights;
};
std::shared_ptr<const SingerAssets> load_assets(const std::filesystem::path &);
}
