#include "engine/community_models/ditto/assets.h"

namespace engine::community_models::ditto {
std::shared_ptr<const ModelAssets> load_assets(const std::filesystem::path & path) {
    auto assets = std::make_shared<ModelAssets>();
    assets->resources = model_spec::load_resource_bundle_for_family(path, "ditto");
    assets->config = assets->resources.parse_json("config");
    assets->renderer = assets->resources.open_tensor_source("renderer");
    assets->face = assets->resources.open_tensor_source("face");
    assets->eye = assets->resources.open_tensor_source("eye");
    assets->hubert = assets->resources.open_tensor_source("hubert");
    assets->lmdm = assets->resources.open_tensor_source("lmdm");
    return assets;
}
} // namespace engine::community_models::ditto
