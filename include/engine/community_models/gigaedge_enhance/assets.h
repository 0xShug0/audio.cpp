#pragma once

#include "engine/framework/assets/resource_bundle.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace engine::community_models::gigaedge_enhance {

inline constexpr int kMaxModelInputCtxLen = 64;

struct Fast8ConvolutionSpec {
    std::string name;
    int group = 0;
    int kernel_size = 0;
    int input_channels = 0;
    int output_channels = 0;
    float input_scale = 0.0f;
    int input_zero_point = 0;
    float output_scale = 0.0f;
    int output_zero_point = 0;
};

struct Config {
    std::string model_type;
    int sampling_freq = 48000;
    int frame_size_ms = 32;
    int frame_stride_ms = 16;
    std::string window_type;
    int num_freqs = 769;
    int num_mels = 160;
    int model_input_ctx_len = 0;
    int fb_hidden_size = 256;
    int blend_num_blocks = 5;
    bool hybrid = false;
    bool fast8 = false;
    bool skip_zeroed_chunks = false;
    float projection_input_scale = 0.0f;
    int projection_input_zero_point = 0;
    float projection_output_scale = 0.0f;
    int projection_output_zero_point = 0;
    std::vector<Fast8ConvolutionSpec> convolutions;
};

struct Assets {
    assets::ResourceBundle resources;
    std::shared_ptr<const assets::TensorSource> tensors;
    Config config;
};

std::shared_ptr<const Assets> load_assets(const std::filesystem::path & path);

}  // namespace engine::community_models::gigaedge_enhance

namespace engine::models::gigaedge_enhance {
using Config = community_models::gigaedge_enhance::Config;
using Assets = community_models::gigaedge_enhance::Assets;
using community_models::gigaedge_enhance::load_assets;
}  // namespace engine::models::gigaedge_enhance
