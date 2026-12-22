#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/io/binary.h"
#include "engine/framework/io/json.h"
#include "engine/framework/model_spec/package.h"
#include "engine/models/kokoro_tts/assets.h"
#include "engine/models/kokoro_tts/g2p_multilingual.h"

#include <filesystem>
#include <cmath>
#include <cstring>
#include <string>
#include <stdexcept>
#include <vector>

namespace engine::models::kokoro_tts {

std::string language_code_from_voice_id(const std::string & voice_id) {
    if (voice_id.size() < 2 || (voice_id[1] != 'f' && voice_id[1] != 'm')) {
        throw std::runtime_error("invalid Kokoro voice id: " + voice_id);
    }
    return std::string(1, voice_id[0]);
}

namespace {

std::vector<float> read_f32_file_exact(const std::filesystem::path & path, size_t expected_values) {
    const auto blob = engine::io::read_binary_blob(path);
    const size_t expected_bytes = expected_values * sizeof(float);
    if (blob.size() != expected_bytes) {
        throw std::runtime_error(
            "unexpected Kokoro voice pack size for " + path.string() +
            ": expected " + std::to_string(expected_bytes) +
            " bytes, got " + std::to_string(blob.size()));
    }
    std::vector<float> values(expected_values, 0.0f);
    std::memcpy(values.data(), blob.data(), expected_bytes);
    return values;
}

}  // namespace

std::shared_ptr<const KokoroAssets> load_kokoro_assets(const std::filesystem::path & model_path) {
    auto resources = engine::model_spec::load_resource_bundle_for_family(model_path, "kokoro_tts");
    auto config = resources.parse_json("config");
    if (!config.is_object()) {
        throw std::runtime_error("Kokoro config root must be an object");
    }
    auto voices = resources.parse_json("voices");
    if (!voices.is_object()) {
        throw std::runtime_error("Kokoro voices.json root must be an object");
    }
    auto weights = resources.open_tensor_source("weights");
    const auto & root = resources.model_root();

    auto assets = std::make_shared<KokoroAssets>();
    assets->resources = resources;
    assets->multilingual_g2p = std::make_shared<MultilingualG2P>(root);
    assets->model_root = root;
    assets->config = std::move(config);
    assets->model_weights = std::move(weights);
    assets->weight_config = modules::parse_styletts2_config(assets->config);
    assets->context_length = assets->weight_config.plbert_max_position_embeddings;
    assets->weight_config.load_pooler = true;
    assets->weight_config.resblock_kernel_sizes = {3, 7, 11};

    const auto * vocab = assets->config.find("vocab");
    if (vocab == nullptr || !vocab->is_object()) {
        throw std::runtime_error("Kokoro config.json is missing vocab object");
    }
    for (const auto & [symbol, value] : vocab->as_object()) {
        assets->vocab[symbol] = static_cast<int32_t>(value.as_i64());
    }

    for (const auto & [voice_id, value] : voices.as_object()) {
        if (!value.is_object()) {
            throw std::runtime_error("Kokoro voice entry must be an object: " + voice_id);
        }
        KokoroVoicePack pack;
        pack.id = voice_id;
        pack.language_code = language_code_from_voice_id(voice_id);
        const auto & object = value.as_object();
        const auto rows_it = object.find("rows");
        const auto cols_it = object.find("cols");
        const auto path_it = object.find("path");
        if (rows_it == object.end() || cols_it == object.end() || path_it == object.end()) {
            throw std::runtime_error("Kokoro voice entry is missing rows/cols/path: " + voice_id);
        }
        pack.rows = rows_it->second.as_i64();
        pack.cols = cols_it->second.as_i64();
        pack.values = read_f32_file_exact(
            root / "voices" / path_it->second.as_string(),
            static_cast<size_t>(pack.rows * pack.cols));
        assets->voices.emplace(voice_id, std::move(pack));
    }

    return assets;
}

std::shared_ptr<const kokoro_ggml::KokoroWeights> load_kokoro_backend_weights(
    const KokoroAssets & assets,
    ggml_backend_t backend,
    engine::core::BackendType backend_type,
    engine::assets::TensorStorageType matmul_storage_type,
    engine::assets::TensorStorageType conv_storage_type,
    size_t weight_context_bytes) {
    if (!assets.model_weights) {
        throw std::runtime_error("Kokoro assets are missing model weights");
    }
    auto weights = std::make_shared<kokoro_ggml::KokoroWeights>();
    weights->store = std::make_shared<core::BackendWeightStore>(
        backend, backend_type, "kokoro.weights", weight_context_bytes);
    modules::bind_styletts2_weights(*weights, assets.weight_config, *assets.model_weights,
                                    matmul_storage_type, conv_storage_type);
    assets.model_weights->release_storage();
    return weights;
}

}  // namespace engine::models::kokoro_tts
