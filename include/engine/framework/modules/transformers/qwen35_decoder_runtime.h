#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/modules/gated_delta_net_module.h"
#include "engine/framework/modules/norm_modules.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace engine::moe { class MoePreparedGraph; }

namespace engine::modules {

struct Qwen35DecoderConfig {
    int64_t vocab_size = 248096;
    int64_t hidden_size = 4096;
    int64_t intermediate_size = 12288;
    int64_t layers = 32;
    int64_t heads = 16;
    int64_t kv_heads = 4;
    int64_t head_dim = 256;
    int64_t full_attention_interval = 4;
    int64_t linear_conv_kernel_dim = 4;
    int64_t linear_key_head_dim = 128;
    int64_t linear_num_key_heads = 16;
    int64_t linear_num_value_heads = 32;
    int64_t linear_value_head_dim = 128;
    float rms_norm_eps = 1.0e-6F;
    float rope_theta = 10000000.0F;
    float partial_rotary_factor = 0.25F;
    std::string weight_prefix = "backbone_llm.model.language_model";
    // With untied embeddings, empty omits the output projection for hidden-state consumers.
    std::string lm_head_prefix = "backbone_llm.lm_head";
    bool tie_word_embeddings = false;
    bool round_bf16_activations = false;
    int64_t decode_cache_steps = 2048;
    // Allocate cached-decode state on first use instead of construction.
    bool lazy_decode_cache = false;
    RMSNormLowering rms_norm_lowering = RMSNormLowering::Default;
    ggml_prec projection_precision = GGML_PREC_DEFAULT;
    GatedDeltaNetQkNorm linear_qk_norm = GatedDeltaNetQkNorm::L2;
    GatedDeltaNetValueHeadOrder linear_value_head_order = GatedDeltaNetValueHeadOrder::Grouped;
    // Optional layer-specific feed-forward graph, e.g. resident routed experts.
    // The input has already passed the decoder's post-attention norm.
    std::function<core::TensorValue(core::ModuleBuildContext &, size_t, const core::TensorValue &)> feed_forward_override;
    // Selects a prepared decoder graph for callers with cross-backend experts.
    std::function<core::TensorValue(moe::MoePreparedGraph &, size_t, const core::TensorValue &)> scheduled_feed_forward;
};

struct Qwen35DecoderForwardResult {
    std::vector<float> hidden;
    int64_t steps = 0;
};

class Qwen35DecoderRuntime {
public:
    Qwen35DecoderRuntime(
        std::shared_ptr<const engine::assets::TensorSource> weights,
        Qwen35DecoderConfig config,
        engine::core::ExecutionContext & execution,
        size_t graph_arena_bytes,
        size_t weight_context_bytes,
        engine::assets::TensorStorageType storage_type);
    ~Qwen35DecoderRuntime();

    Qwen35DecoderRuntime(const Qwen35DecoderRuntime &) = delete;
    Qwen35DecoderRuntime & operator=(const Qwen35DecoderRuntime &) = delete;

    std::vector<float> token_embedding(const std::vector<int32_t> & token_ids);
    Qwen35DecoderForwardResult forward_embeddings(const std::vector<float> & embeddings, int64_t steps);
    std::vector<float> lm_head(const std::vector<float> & hidden);
    void release_graphs();

    class DecodeSession {
    public:
        virtual ~DecodeSession() = default;
        virtual void reset() = 0;
        virtual Qwen35DecoderForwardResult prefill_embeddings(
            const std::vector<float> & embeddings,
            int64_t steps) = 0;
        virtual std::vector<float> run_embedding_step(const std::vector<float> & embedding) = 0;
        virtual int64_t valid_steps() const noexcept = 0;
    };

    std::unique_ptr<DecodeSession> create_decode_session(int64_t cache_steps);
    // Owns separate attention and recurrent state. The execution context must
    // outlive the session. Calls on one execution context are serialized.
    std::unique_ptr<DecodeSession> create_independent_decode_session(int64_t cache_steps);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::modules
