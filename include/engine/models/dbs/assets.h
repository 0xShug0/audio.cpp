#pragma once

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/assets/tensor_source.h"
#include <filesystem>
#include <memory>
#include <vector>
#include <unordered_map>

namespace engine::models::dbs {
enum class Backbone { Bsrnn, Tiger };
struct Region {
    int64_t start, end, slots, tokens;
    bool energy;
};
struct Config {
    Backbone backbone;
    int64_t dim, depth, hidden, upsampling_depth;
    int sample_rate;
    float energy_delta_bias = 0;
    int64_t chunk_samples, hop_samples;
    std::vector<Region> regions;
};
struct RoutingParameters {
    std::vector<float> bias;
    float temperature = 0, alpha = 0, beta = 0, gamma = 0, residual = 0;
    float boundary_gain = 0, interior_gain = 0;
};
struct Assets {
    assets::ResourceBundle resources;
    std::shared_ptr<const assets::TensorSource> tensors;
    Config config;
    std::vector<float> window;
    std::vector<RoutingParameters> routing;
    std::unordered_map<std::string, float> scalar_weights;
    float energy_strength = 0;
};
std::shared_ptr<const Assets> load_assets(const std::filesystem::path & path);
}
