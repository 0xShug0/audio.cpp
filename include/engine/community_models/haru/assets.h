#pragma once

#include "engine/community_models/haru/audio_projection.h"
#include "engine/community_models/haru/backbone.h"
#include "engine/community_models/haru/codec.h"
#include "engine/community_models/haru/meanflow.h"
#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/assets/tensor_source.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <string>

namespace engine::community_models::haru {

struct PackageAssets {
    std::shared_ptr<const assets::TensorSource> weights;
    MeanFlowConfig head;
    AudioProjectionConfig projections;
    CodecConfig codec;
    std::filesystem::path tokenizer;
    std::string profile;
    std::string backbone_layout;
    std::optional<BackboneConfig> backbone;
};

PackageAssets load_package(const std::filesystem::path & path);
PackageAssets load_package(const assets::ResourceBundle & resources);

}  // namespace engine::community_models::haru
