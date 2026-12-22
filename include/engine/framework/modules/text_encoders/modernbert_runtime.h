#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/core/execution_context.h"

#include <optional>
#include <string>
#include <vector>
#include <memory>

namespace engine::core { class BackendWeightStore; }

namespace engine::modules {

enum class ModernBertAttentionKind { Full, Sliding };

struct ModernBertEncoderConfig {
    int64_t hidden_size = 0;
    int64_t layers = 0;
    int64_t attention_heads = 0;
    int64_t intermediate_size = 0;
    int64_t vocab_size = 0;
    float norm_eps = 1.0e-5F;
    float full_rope_theta = 160000.0F;
    float sliding_rope_theta = 10000.0F;
    // Inclusive radius: a local query can see keys with |q-k| <= radius.
    int64_t sliding_window = 0;
    std::vector<ModernBertAttentionKind> layer_attention;
};

struct ModernBertEncoderLayerWeights {
    NormWeights attention_norm;
    LinearWeights qkv;
    LinearWeights out_proj;
    NormWeights mlp_norm;
    LinearWeights mlp_in;
    LinearWeights mlp_out;
};

struct ModernBertEncoderWeights {
    core::TensorValue embedding;
    NormWeights embedding_norm;
    NormWeights final_norm;
    std::vector<ModernBertEncoderLayerWeights> layers;
};

// Canonical ModernBERT tensor names, relative to the supplied checkpoint prefix.
// Upload and ownership remain with the caller's weight store.
ModernBertEncoderWeights load_modernbert_encoder_weights(core::BackendWeightStore &store,
    const assets::TensorSource &source, const std::string &prefix,
    const ModernBertEncoderConfig &config, assets::TensorStorageType storage);

class ModernBertEncoderModule {
public:
    explicit ModernBertEncoderModule(ModernBertEncoderConfig config);
    core::TensorValue build(core::ModuleBuildContext &ctx, const core::TensorValue &input_ids,
        const core::TensorValue &mask, const core::TensorValue &full_attention_mask,
        const core::TensorValue &sliding_attention_mask, const core::TensorValue &positions,
        const ModernBertEncoderWeights &weights) const;
private:
    ModernBertEncoderConfig config_;
};



struct ModernBertEncoderRuntimeWeights {
    // Owns all storage referenced by encoder; may be shared by serial runtimes.
    std::shared_ptr<const void> storage;
    ModernBertEncoderWeights encoder;
};

struct ModernBertEncoderRuntimeOptions {
    std::string label = "modernbert_encoder";
    size_t graph_metadata_bytes = 32ull * 1024ull * 1024ull;
    size_t graph_nodes = 65536;
};

// Session-owned, serial encoder. Retains one exact-shape graph, replacing it
// when the sequence length changes. ExecutionContext must outlive the runtime.
// Inputs are token IDs, not text: tokenization and normalization are caller-owned.
class ModernBertEncoderRuntime {
public:
    ModernBertEncoderRuntime(core::ExecutionContext &execution, ModernBertEncoderConfig config,
        ModernBertEncoderRuntimeWeights weights, ModernBertEncoderRuntimeOptions options = {});
    ~ModernBertEncoderRuntime();
    ModernBertEncoderRuntime(const ModernBertEncoderRuntime &) = delete;
    ModernBertEncoderRuntime &operator=(const ModernBertEncoderRuntime &) = delete;

    // Returns token-major hidden states, including zeroed masked rows.
    // Empty mask means all tokens are valid; otherwise it contains one 0/1 per token.
    std::vector<float> encode(const std::vector<int32_t> &token_ids,
        const std::vector<uint8_t> &mask = {});
    void release_graphs();

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace engine::modules
