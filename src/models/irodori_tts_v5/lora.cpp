#include "engine/models/irodori_tts_v5/lora.h"

#include "engine/framework/assets/weight_adapter.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"

#include <filesystem>
#include <stdexcept>
#include <utility>

namespace engine::models::irodori_tts_v5 {
namespace {

constexpr const char * kAdapterConfig = "adapter_config.json";

[[noreturn]] void reject(const std::string & message) {
    throw runtime::InvalidRequestError("Irodori-TTS v5 LoRA: " + message);
}

assets::WeightAdapter read_adapter(const assets::TensorSource & base, const std::filesystem::path & path,
                                   float strength) {
    if (!std::filesystem::exists(path)) {
        reject("adapter not found: " + path.string());
    }
    const auto directory = std::filesystem::is_directory(path) ? path : path.parent_path();
    if (!std::filesystem::is_regular_file(directory / kAdapterConfig)) {
        reject(std::string("requires ") + kAdapterConfig + " beside " + path.string());
    }
    assets::WeightAdapterReadOptions read_options;
    read_options.strength = strength;
    read_options.require_scaling_metadata = true;
    read_options.require_complete_saved_modules = true;
    auto adapter = assets::read_weight_adapter(path, read_options);

    // The adapter names tensors as the checkpoint does.
    assets::WeightAdapterBindings bindings;
    for (const auto & tensor : base.tensors()) {
        bindings.add(tensor.name, tensor.name);
    }
    return assets::bind_weight_adapter(base, std::move(adapter), bindings, assets::WeightMergeMode::DeltaF32);
}

}  // namespace

std::shared_ptr<const IrodoriV5Assets> apply_irodori_tts_v5_lora(
    std::shared_ptr<const IrodoriV5Assets> assets, const std::unordered_map<std::string, std::string> & options) {
    const auto path = runtime::find_option(options, {"irodori_tts_v5.lora"});
    if (!path || path->empty()) {
        return assets;
    }
    float strength = 1.0F;
    try {
        strength = runtime::parse_finite_float_option(options, {"irodori_tts_v5.lora_scale"}).value_or(1.0F);
    } catch (const std::runtime_error & error) {
        reject(error.what());
    }
    assets::WeightAdapter adapter;
    try {
        adapter = read_adapter(*assets->model_weights, std::filesystem::u8path(*path), strength);
    } catch (const runtime::InvalidRequestError &) {
        throw;
    } catch (const std::runtime_error & error) {
        reject(std::string(error.what()) + "; an adapter only fits the checkpoint it was trained on");
    }
    engine::debug::log_message(engine::debug::LogLevel::Info, "irodori_tts_v5",
        "lora: " + *path + ", updates=" + std::to_string(adapter.updates.size()) +
        ", replacements=" + std::to_string(adapter.replacements.size()));
    auto adapted = std::make_shared<IrodoriV5Assets>(*assets);
    adapted->model_weights =
        assets::make_weight_adapter_source(assets->model_weights, std::move(adapter), "irodori_tts_v5.lora");
    return adapted;
}

}  // namespace engine::models::irodori_tts_v5
