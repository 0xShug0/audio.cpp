#pragma once

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/text_encoders/t5_encoder_runtime.h"
#include "engine/framework/modules/transformers/transformer_blocks.h"

#include <filesystem>
#include <memory>
#include <vector>

namespace engine::community_models::musicgen {

struct MusicGenAssets {
    assets::ResourceBundle resources;
    std::shared_ptr<const assets::TensorSource> lm_weights;
    std::shared_ptr<const assets::TensorSource> text_weights;
    std::shared_ptr<const assets::TensorSource> codec_weights;

    // Language model (decoder).
    int64_t dim = 1024;
    int64_t layers = 24;
    int64_t heads = 16;
    int64_t head_dim = 64;
    int64_t ff_dim = 4096;
    int64_t cond_dim = 768;
    int64_t n_q = 4;
    int64_t card = 2048;
    int64_t special_token_id = 2048;

    // Text encoder (T5-base).
    modules::T5BaseEncoderConfig text_config;
    int64_t max_text_tokens = 512;

    // EnCodec 32 kHz decoder.
    int64_t sample_rate = 32000;
    int64_t frame_rate = 50;
    int64_t codec_latent_dim = 128;
    int64_t codec_n_filters = 64;
    int64_t codec_bottleneck_channels = 1024;
    int64_t codec_kernel_size = 7;
    int64_t codec_residual_kernel_size = 3;
    int64_t codec_last_kernel_size = 7;
    int64_t codec_lstm_layers = 2;
    int64_t codec_residual_layers = 1;
    std::vector<int64_t> codec_ratios{8, 5, 4, 4}; // decoder (upsampling) order
    int64_t rvq_bins = 2048;
    int64_t rvq_dim = 128;
};

std::shared_ptr<const MusicGenAssets> load_musicgen_assets(const std::filesystem::path & model_path);

struct MusicGenLmWeights {
    std::shared_ptr<core::BackendWeightStore> store;
    std::vector<core::TensorValue> embeddings;              // [n_q] {card+1, dim}
    std::vector<modules::LinearWeights> heads;              // [n_q] {dim -> card}
    modules::LinearWeights cond_proj;                       // {cond_dim -> dim}
    modules::NormWeights out_norm;
    std::vector<modules::TransformerDecoderBlockWeights> layers;
};

MusicGenLmWeights load_musicgen_lm_weights(const MusicGenAssets & assets,
                                           core::ExecutionContext & execution,
                                           assets::TensorStorageType storage_type);

modules::T5EncoderRuntimeWeights load_musicgen_text_weights(
    const MusicGenAssets & assets, core::ExecutionContext & execution,
    assets::TensorStorageType storage_type);

} // namespace engine::community_models::musicgen
