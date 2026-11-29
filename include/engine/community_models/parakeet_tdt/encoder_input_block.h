#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/module.h"

namespace engine::community_models::parakeet_tdt {

struct ParakeetTDTAssets;

// An optional block between the subsampling projection and the first
// FastConformer layer, selected at load time by a family's registration.
// build() receives the subsampled frames [1, frames, hidden] and the keep mask
// of valid frames; a reused graph may hold padded frames past them.
class EncoderInputBlock {
public:
    virtual ~EncoderInputBlock() = default;
    virtual core::TensorValue build(
        core::ModuleBuildContext & ctx, const core::TensorValue & frames, const core::TensorValue & keep_mask) const = 0;
};

}  // namespace engine::community_models::parakeet_tdt
