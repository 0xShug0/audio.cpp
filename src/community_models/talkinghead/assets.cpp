#include "engine/community_models/talkinghead/assets.h"

namespace engine::community_models::talkinghead {
std::shared_ptr<const ModelAssets> load_assets(const std::filesystem::path & path) {
    auto assets = std::make_shared<ModelAssets>();
    assets->resources = model_spec::load_resource_bundle_for_family(path, "talkinghead");
    assets->config = assets->resources.parse_json("config");
    // Model assets are shared across sessions; each session uploads its own
    // weights while the sources retain their framework-managed mappings.
    const assets::TensorSourceOptions shared_sources{true};
    assets->renderer = assets->resources.open_tensor_source("renderer", shared_sources);
    assets->portrait_motion = assets->resources.open_tensor_source("portrait_motion", shared_sources);
    assets->eye = assets->resources.open_tensor_source("eye", shared_sources);
    assets->audio = assets->resources.open_tensor_source("audio", shared_sources);
    assets->lmdm = assets->resources.open_tensor_source("lmdm", shared_sources);
    return assets;
}
} // namespace engine::community_models::talkinghead
