#pragma once

#include "engine/community_models/gigaedge_enhance/assets.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/recurrent_modules.h"
#include "engine/framework/modules/streaming_conv_modules.h"

#include <array>
#include <cstdint>
#include <vector>

namespace engine::community_models::gigaedge_enhance {

inline constexpr int64_t kGeneratorInputFeatures = 6;
inline constexpr int64_t kGeneratorChannels = 64;
inline constexpr int64_t kGeneratorTemporalHidden = 64;
inline constexpr int64_t kGeneratorFrequencyChannels = 128;
inline constexpr int64_t kGeneratorFrequencyKernel = 9;
inline constexpr int64_t kGeneratorBlocks = 5;
inline constexpr int64_t kGeneratorFrequencyBlocks = 3;
inline constexpr int64_t kGeneratorTemporalBlocks = 2;

struct SnrEmbeddingWeights {
    core::TensorValue fourier_basis;
    modules::LinearWeights proj0;
    modules::LinearWeights proj2;
};

struct PrefixWeights {
    modules::LinearWeights mel_scale;
    core::TensorValue fb_norm_gamma;
    core::TensorValue fb_norm_beta;
    SnrEmbeddingWeights snr_fb;
    SnrEmbeddingWeights snr_sb;
    modules::LinearWeights fb_film;
    modules::LinearWeights sb_film;
    std::vector<float> mel_scale_values;
    std::vector<float> fb_norm_gamma_values;
    std::vector<float> fb_norm_beta_values;
};

struct FbModelWeights {
    modules::NormWeights layer_norm1;
    modules::NormWeights layer_norm2;
    std::array<modules::GRUCellWeights, 2> gru;
    modules::LinearWeights fc_output_layer;
};

struct ResidualBlockWeights {
    modules::DepthwiseConv1dWeights depthwise1;
    modules::DepthwiseConv1dWeights depthwise2;
    modules::Conv1dWeights pointwise1;
    modules::Conv1dWeights pointwise2;
    core::TensorValue act1;
    core::TensorValue act2;
};

struct BlenderWeights {
    ResidualBlockWeights sb_processor;
    std::vector<ResidualBlockWeights> blocks;
    modules::Conv1dWeights final_conv;
};

struct GeneratorFrequencyBlockWeights {
    modules::NormWeights norm;
    modules::DepthwiseConv1dWeights depthwise;
    modules::LinearWeights pointwise0;
    modules::LinearWeights pointwise3;
};

struct GeneratorTemporalBlockWeights {
    modules::NormWeights norm;
    modules::GRUCellWeights gru;
    modules::LinearWeights proj;
};

struct GeneratorWeights {
    modules::LinearWeights mel_analysis;
    modules::LinearWeights input_projection;
    std::vector<GeneratorFrequencyBlockWeights> frequency_blocks;
    std::vector<GeneratorTemporalBlockWeights> temporal_blocks;
    modules::NormWeights output_norm;
    modules::LinearWeights output_projection;
    modules::LinearWeights mel_to_linear;
};

struct Fast8Weights {
    modules::LinearWeights aligner;
    modules::NormWeights layer_norm1;
    modules::NormWeights layer_norm2;
    std::array<modules::LSTMCellWeights, 2> lstm;
    std::vector<modules::Conv1dWeights> convolutions;
    modules::LinearWeights fc_output_layer;
};

struct NetworkWeights {
    PrefixWeights prefix;
    FbModelWeights fb_model;
    BlenderWeights blender;
    GeneratorWeights generator;
    Fast8Weights fast8;
};

// Bind only the tensors needed by the selected execution plan before store.upload().
void load_network_weights(core::BackendWeightStore & store,
                          const assets::TensorSource & source,
                          const Config & config,
                          bool rknn_prefix_only,
                          NetworkWeights & weights);

}  // namespace engine::community_models::gigaedge_enhance
