#pragma once

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/runtime/model.h"

#include "engine/community_models/overtone/config.h"

#include <filesystem>
#include <memory>
#include <string>

namespace engine::models::overtone {

struct Assets {
    assets::ResourceBundle resources;
    // The architecture the checkpoint describes itself with.
    Config config;
    // The model path when it names one safetensors file of a package directory.
    std::filesystem::path selected_file;
};

// One checkpoint: the GGUF "weights" source with its embedded config, or a
// local overtone-base/-small.safetensors with its sibling config JSON.
struct Checkpoint {
    std::string config_json;
    std::shared_ptr<const assets::TensorSource> tensors;
};

std::shared_ptr<const Assets> load_assets(const std::filesystem::path & path);

Checkpoint open_checkpoint(const Assets & assets);

std::shared_ptr<runtime::IVoiceModelLoader> make_overtone_loader();

}  // namespace engine::models::overtone