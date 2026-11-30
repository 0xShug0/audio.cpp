#pragma once

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/assets/tensor_source.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace engine::community_models::nemo_conformer_ctc {

struct NemoConformerCtcConfig {
    int sample_rate = 16000;
    int64_t n_mels = 80;
    int64_t n_fft = 512;
    int64_t win_length = 400;
    int64_t hop_length = 160;
    float preemphasis = 0.97f;
    float log_zero_guard = 0x1p-24f;
    int64_t subsampling_factor = 4;
    int64_t subsampling_channels = 176;
    int64_t subsampling_kernel = 3;
    int64_t subsampling_stride = 2;
    int64_t subsampling_padding = 1;
    int64_t hidden_size = 176;
    int64_t num_layers = 16;
    int64_t num_heads = 4;
    int64_t intermediate_size = 704;
    int64_t conv_kernel_size = 31;
    int64_t vocab_size = 1025;
    int32_t blank_id = 1024;
    int32_t unk_id = 0;
    float xscale = 0.0f;
    float layer_norm_eps = 1.0e-5f;
    float batch_norm_eps = 1.0e-5f;
    int64_t max_position_embeddings = 5000;
    std::string language = "en";
};

struct NemoConformerCtcAssets {
    engine::assets::ResourceBundle resources;
    NemoConformerCtcConfig config;
    std::vector<std::string> tokens;
    std::shared_ptr<const engine::assets::TensorSource> weights;
};

[[nodiscard]] int64_t compute_subsampled_length(
    int64_t input_frames,
    int64_t kernel_size = 3,
    int64_t stride = 2,
    int64_t padding = 1);

[[nodiscard]] std::vector<std::string> parse_nemo_tokens_text(std::string_view text);

[[nodiscard]] std::string decode_nemo_tokens(
    const std::vector<std::string> & tokens,
    const std::vector<int32_t> & ids,
    int32_t blank_id,
    int32_t unk_id = 0);

[[nodiscard]] std::shared_ptr<const NemoConformerCtcAssets> load_nemo_conformer_ctc_assets(
    const std::filesystem::path & model_path);

}  // namespace engine::community_models::nemo_conformer_ctc
