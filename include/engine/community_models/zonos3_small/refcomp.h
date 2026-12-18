#pragma once

#include "engine/community_models/zonos3_small/assets.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"

#include <memory>
#include <vector>

namespace engine::models::zonos3::small {

// The ZONOS3-Small reference compressor (refcomp.gguf): 16-layer bidirectional encoder + projections, turning
// wave-encoder latents of context audio into backbone input rows (x frames per row).
class Refcomp {
public:
    Refcomp(std::shared_ptr<const assets::TensorSource> source, const RefcompHparams & hparams,
            core::ExecutionContext & execution);
    ~Refcomp();
    Refcomp(const Refcomp &) = delete;
    Refcomp & operator=(const Refcomp &) = delete;

    // latents: row-major [frames][latent_dim], rounded to BF16 first as in training; x: frames per row, 1..max_x. The
    // segment is encoded as if alone (positions start at its first frame). Returns row-major
    // [ceil(frames / x)][out_dim] F32 rows.
    std::vector<float> encode(const std::vector<float> & latents, int x);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::models::zonos3::small
