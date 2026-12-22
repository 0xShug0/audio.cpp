#pragma once

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/modules/speech_decoders/styletts2_runtime.h"
#include "engine/framework/core/module.h"
#include "engine/framework/io/json.h"
#include "engine/community_models/kitten_tts/routing.h"

#include <ggml.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine::models::kitten_tts {
struct KittenWeights : modules::StyleTts2Weights {
    KittenVariant variant = KittenVariant::Mini08;
};

struct KittenVoicePack {
    std::string id;
    std::string language_code;
    int64_t rows = 0;
    int64_t cols = 0;
    std::vector<float> values;
};

struct KittenAssets {
    const KittenRoute * route = nullptr;
    std::filesystem::path model_root;
    engine::assets::ResourceBundle resources;
    engine::io::json::Value config;
    modules::StyleTts2Config weight_config;
    std::shared_ptr<const engine::assets::TensorSource> model_weights;
    int64_t context_length = 512;
    std::unordered_map<std::string, int32_t> vocab;
    std::unordered_map<std::string, KittenVoicePack> voices;
    std::unordered_map<std::string, std::string> voice_aliases;
    std::unordered_map<std::string, float> speed_priors;
    std::unordered_map<std::string, std::string> voice_languages;
};

std::shared_ptr<const KittenAssets> load_kitten_assets(const std::filesystem::path &model_root);

std::shared_ptr<const KittenWeights> load_kitten_backend_weights(const KittenAssets &assets, ggml_backend_t backend,
                                                                 engine::core::BackendType backend_type,
                                                                 engine::assets::TensorStorageType matmul_storage_type,
                                                                 engine::assets::TensorStorageType conv_storage_type,
                                                                 size_t weight_context_bytes);

} // namespace engine::models::kitten_tts
