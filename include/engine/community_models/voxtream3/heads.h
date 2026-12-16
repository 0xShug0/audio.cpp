#pragma once

#include "engine/community_models/voxtream3/phonemes.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"

#include "engine/framework/modules/feed_forward_modules.h"
#include "engine/framework/modules/norm_modules.h"

#include <memory>
#include <vector>

namespace engine::community_models::voxtream3 {

struct MogConfig {
    int64_t hidden_size = 1024;
    int64_t intermediate_size = 4096;
    int64_t latent_size = 256;
    int64_t components = 1024;
    int64_t rank = 64;
    float norm_eps = 1e-6F;
    float min_log_std = -4.0F;
};

struct MogLayerWeights {
    modules::NormWeights pre_norm;
    modules::GatedFeedForwardWeights mlp;
    modules::NormWeights post_norm;
};

struct MogWeights {
    std::vector<MogLayerWeights> layers;
    modules::NormWeights final_norm;
    modules::LinearWeights logits;
    modules::LinearWeights residual;
    modules::LinearWeights log_std;
    // GGML dimensions [hidden, rank, components] and [rank, latent, components].
    core::TensorValue coordinates;
    core::TensorValue bases;
};

// Builds the most probable component's mean, as upstream MoGHead.sample does.
// The owning session retains the graph and its allocations across audio frames.
class MogHead {
public:
    explicit MogHead(MogConfig config);
    core::TensorValue build(core::ModuleBuildContext & ctx,
                            const core::TensorValue & input,
                            const MogWeights & weights,
                            const core::TensorValue & guidance_scale, bool cfg) const;

private:
    MogConfig config_;
};


struct SemanticOutput {
    std::vector<float> logits;
    std::vector<float> depth_condition;
};

struct AcousticOutput {
    std::vector<float> residual;
    std::vector<float> latent;
};

class HeadRuntime {
public:
    HeadRuntime(core::ExecutionContext & execution, const assets::TensorSource & source,
                assets::TensorStorageType storage);
    ~HeadRuntime();
    std::vector<float> embed_phones(const std::vector<PhoneRow> & rows, const std::vector<int32_t> & languages);
    std::vector<float> embed_codes(const std::vector<int32_t> & codes);
    std::vector<float> audio_input(const std::vector<int32_t> & codes, const std::vector<float> & residual,
                                  const std::array<int32_t, 2> & special);
    std::vector<float> project_speaker(const std::vector<float> & embedding);
    SemanticOutput semantic(const std::vector<float> & hidden, const std::vector<float> & speaker);
    std::vector<float> depth_logits(const std::vector<float> & hidden, int level);
    AcousticOutput acoustic(const std::vector<float> & hidden, const std::vector<float> & condition,
                             const std::vector<float> & prefix, float guidance);
    std::vector<float> acoustic_codes_latent(const std::vector<int32_t> & acoustic_codes, size_t first_level = 0) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::community_models::voxtream3
