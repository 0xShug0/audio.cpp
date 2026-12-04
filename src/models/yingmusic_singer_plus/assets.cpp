#include "engine/models/yingmusic_singer_plus/assets.h"
#include "engine/framework/model_spec/package.h"

namespace engine::models::yingmusic_singer_plus {
std::shared_ptr<const SingerAssets> load_assets(const std::filesystem::path & path) {
    auto result = std::make_shared<SingerAssets>();
    result->resources = model_spec::load_resource_bundle_for_family(path, "yingmusic_singer_plus");
    result->weights = result->resources.open_tensor_source("weights");
    return result;
}
}
