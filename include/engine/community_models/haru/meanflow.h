#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace engine::assets {
class GgufMetadata;
class TensorSource;
enum class TensorStorageType;
}

namespace engine::core {
class ExecutionContext;
}

namespace engine::community_models::haru {

struct MeanFlowConfig {
    int64_t hidden_size;
    int64_t latent_dim;
    int64_t ffn_size;
    int64_t layers;
    float norm_epsilon;
    float interval_embedding;
    float min_guidance;
    float max_guidance;
};

// Read the head configuration from a speech.cpp Haru layout 1 or 2 GGUF.
MeanFlowConfig meanflow_config_from_gguf(const assets::GgufMetadata & metadata);

// Haru generates one normalized codec latent from the current language-model
// hidden state and caller-supplied noise. The execution context outlives the head.
class MeanFlowHead {
public:
    MeanFlowHead(const assets::TensorSource & weights, MeanFlowConfig config,
        const core::ExecutionContext & execution, assets::TensorStorageType storage);
    ~MeanFlowHead();

    MeanFlowHead(const MeanFlowHead &) = delete;
    MeanFlowHead & operator=(const MeanFlowHead &) = delete;

    std::vector<float> sample(const std::vector<float> & hidden,
        const std::vector<float> & noise, float guidance);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::community_models::haru
