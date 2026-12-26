#pragma once

#include "engine/framework/modules/conformer_modules.h"

#include "engine/community_models/sortformer_diar/assets.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/modules/attention/types.h"
#include "engine/framework/modules/conformer_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace engine::community_models::sortformer_diar {

struct SortformerV2TransformerLayerWeights {
    modules::NormWeights self_attn_layer_norm;
    modules::LinearWeights self_attn_q_proj;
    modules::LinearWeights self_attn_k_proj;
    modules::LinearWeights self_attn_v_proj;
    modules::LinearWeights self_attn_out_proj;
    modules::NormWeights final_layer_norm;
    modules::LinearWeights fc1;
    modules::LinearWeights fc2;
};

struct SortformerV2HeadWeights {
    modules::LinearWeights encoder_proj;
    modules::LinearWeights first_hidden_to_hidden;
    modules::LinearWeights single_hidden_to_spks;
};

struct SortformerV2Weights {
    std::shared_ptr<core::BackendWeightStore> store;
    modules::DepthwiseConvSubsamplingWeights subsampling;
    std::vector<modules::RelativeConformerBlockWeights> conformer_layers;
    std::vector<SortformerV2TransformerLayerWeights> transformer_layers;
    SortformerV2HeadWeights head;
};

std::shared_ptr<const SortformerV2Weights> load_sortformer_v2_weights(
    const SortformerV2Assets & assets,
    ggml_backend_t backend,
    core::BackendType backend_type,
    assets::TensorStorageType matmul_storage_type,
    assets::TensorStorageType conv_storage_type,
    size_t weight_context_bytes);

}  // namespace engine::community_models::sortformer_diar
