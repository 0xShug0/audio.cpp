#pragma once

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/modules/weight_binding.h"

namespace engine::models::moss_tts_nano {

struct TransformerLayerWeights {
    modules::NormWeights ln1;
    modules::LinearWeights c_attn;
    modules::LinearWeights c_proj;
    modules::NormWeights ln2;
    modules::LinearWeights fc_in;
    modules::LinearWeights fc_out;
};

inline TransformerLayerWeights load_transformer_layer(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const std::string & prefix,
    assets::TensorStorageType storage,
    int64_t hidden,
    int64_t intermediate) {
    return {
        modules::binding::norm_from_source(store, source, prefix + ".ln_1", hidden),
        modules::binding::linear_from_source(store, source, prefix + ".attn.c_attn", storage, 3 * hidden, hidden, true),
        modules::binding::linear_from_source(store, source, prefix + ".attn.c_proj", storage, hidden, hidden, true),
        modules::binding::norm_from_source(store, source, prefix + ".ln_2", hidden),
        modules::binding::linear_from_source(store, source, prefix + ".mlp.fc_in", storage, intermediate, hidden, true),
        modules::binding::linear_from_source(store, source, prefix + ".mlp.fc_out", storage, hidden, intermediate, true),
    };
}

}  // namespace engine::models::moss_tts_nano
