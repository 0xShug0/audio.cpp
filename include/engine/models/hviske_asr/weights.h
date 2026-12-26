#pragma once

#include "engine/framework/modules/conformer_modules.h"

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/modules/attention/types.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/streaming_conv_modules.h"
#include "engine/models/hviske_asr/assets.h"

#include <memory>
#include <vector>

namespace engine::models::hviske_asr {

struct HviskeConformerWeights {
    modules::DepthwiseConvSubsamplingWeights subsampling;
    std::vector<modules::RelativeConformerBlockWeights> layers;
    engine::modules::LinearWeights encoder_projector;
};

struct HviskeDecoderLayerWeights {
    engine::modules::NormWeights self_norm;
    engine::modules::AttentionWeights self_attn;
    engine::modules::NormWeights cross_norm;
    engine::modules::AttentionWeights cross_attn;
    engine::modules::NormWeights ff_norm;
    engine::modules::LinearWeights ff_in;
    engine::modules::LinearWeights ff_out;
};

struct HviskeDecoderWeights {
    engine::core::TensorValue token_embedding;
    engine::core::TensorValue position_embedding;
    engine::modules::NormWeights embedding_norm;
    std::vector<HviskeDecoderLayerWeights> layers;
    engine::modules::NormWeights final_norm;
    engine::modules::LinearWeights classifier;
};

struct HviskeWeights {
    std::shared_ptr<engine::core::BackendWeightStore> store;
    HviskeConformerWeights encoder;
    HviskeDecoderWeights decoder;
};

std::shared_ptr<const HviskeWeights> load_hviske_weights(
    const HviskeASRAssets & assets,
    ggml_backend_t backend,
    engine::core::BackendType backend_type,
    engine::assets::TensorStorageType matmul_storage_type,
    engine::assets::TensorStorageType conv_storage_type,
    size_t weight_context_bytes);

}  // namespace engine::models::hviske_asr
