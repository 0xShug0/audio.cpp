#pragma once

#include "engine/framework/modules/speech_decoders/vits_runtime.h"

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/assets/tensor_source.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine::models::piper_tts {

struct PiperTtsConfig : modules::VitsConfig {
    std::string espeak_voice;
    std::unordered_map<std::string, int32_t> phoneme_id_map;
};

struct PiperTtsAssets {
    assets::ResourceBundle resources;
    PiperTtsConfig config;
    std::shared_ptr<const assets::TensorSource> weights;
};

std::shared_ptr<const PiperTtsAssets> load_piper_tts_assets(
    const std::filesystem::path & model_path);

}  // namespace engine::models::piper_tts
