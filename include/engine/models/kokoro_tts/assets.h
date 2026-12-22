#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/modules/speech_decoders/styletts2_runtime.h"
#include "engine/framework/core/module.h"
#include "engine/framework/io/json.h"

#include <ggml.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace kokoro_ggml {
using KokoroWeights = engine::modules::StyleTts2Weights;
}

namespace engine::models::kokoro_tts {

std::string language_code_from_voice_id(const std::string & voice_id);

struct KokoroVoicePack {
    std::string id;
    std::string language_code;
    int64_t rows = 0;
    int64_t cols = 0;
    std::vector<float> values;
};

struct KokoroAssets {
    std::shared_ptr<class MultilingualG2P> multilingual_g2p;
    std::filesystem::path model_root;
    engine::assets::ResourceBundle resources;
    engine::io::json::Value config;
    modules::StyleTts2Config weight_config;
    std::shared_ptr<const engine::assets::TensorSource> model_weights;
    int64_t context_length = 512;
    std::unordered_map<std::string, int32_t> vocab;
    std::unordered_map<std::string, KokoroVoicePack> voices;
};

std::shared_ptr<const KokoroAssets> load_kokoro_assets(const std::filesystem::path & model_path);

std::shared_ptr<const kokoro_ggml::KokoroWeights> load_kokoro_backend_weights(
    const KokoroAssets & assets,
    ggml_backend_t backend,
    engine::core::BackendType backend_type,
    engine::assets::TensorStorageType matmul_storage_type,
    engine::assets::TensorStorageType conv_storage_type,
    size_t weight_context_bytes);

}  // namespace engine::models::kokoro_tts
