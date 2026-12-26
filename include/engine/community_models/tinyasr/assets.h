#pragma once

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/assets/tensor_source.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace engine::community_models::tinyasr {

struct Config {
    std::vector<std::string> languages;
    float vad_on = 0.5F;  // speech probabilities at which a region starts and ends
    float vad_off = 0.35F;
    int64_t vocab_size = 0;
    int64_t shared_tokens = 0;
    int64_t tokens_per_language = 0;
    int64_t blank_id = 0;
    int64_t decoder_dim = 0;
    int64_t joiner_dim = 0;
    int64_t pos_dim = 0;
    // One value per Zipformer2 stack.
    std::vector<int64_t> num_encoder_layers;
    std::vector<int64_t> downsampling_factors;
    std::vector<int64_t> encoder_dims;
    std::vector<int64_t> num_heads;
    std::vector<int64_t> query_head_dims;
    std::vector<int64_t> value_head_dims;
    std::vector<int64_t> pos_head_dims;
    std::vector<int64_t> cnn_module_kernels;

    [[nodiscard]] int64_t encoder_dim() const;
};

struct Assets {
    assets::ResourceBundle resources;
    Config config;
    std::vector<std::string> tokens;
    std::shared_ptr<const assets::TensorSource> weights;
    std::shared_ptr<const assets::TensorSource> vad_weights;
};

std::shared_ptr<const Assets> load_assets(const std::filesystem::path & path);

}  // namespace engine::community_models::tinyasr
