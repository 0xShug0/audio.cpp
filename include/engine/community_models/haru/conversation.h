#pragma once

#include "engine/community_models/haru/assets.h"
#include "engine/framework/sampling/hf_sampler.h"
#include "engine/framework/tokenizers/llama_bpe.h"

namespace engine::community_models::haru {

struct ConversationOptions {
    std::string system_prompt;
    std::vector<float> reference_mono_24k;
    uint32_t seed = 0;
    int64_t max_frames = 27000;
    float guidance_scale = 1.5F;
    float temperature = 0.7F;
    int64_t top_k = 25;
    float top_p = 1.0F;
    float eop_bias = 0.0F;
    bool speak_first = false;
};

struct Frame {
    runtime::AudioBuffer audio;
    std::string text;
    int32_t token;
    int64_t index;
    bool done;
};

class ConversationRuntime {
public:
    ConversationRuntime(const PackageAssets & package, core::ExecutionContext & execution,
        assets::TensorStorageType backbone_storage, assets::TensorStorageType audio_storage,
        std::vector<size_t> cpu_expert_layers = {});

private:
    friend class Conversation;
    BackboneConfig backbone_config_;
    CodecConfig codec_config_;
    AudioProjectionConfig projection_config_;
    MeanFlowConfig head_config_;
    Backbone backbone_;
    Codec codec_;
    AudioProjection model_projection_;
    AudioProjection user_projection_;
    MeanFlowHead head_;
    std::shared_ptr<tokenizers::LlamaBpeTokenizer> tokenizer_;
    std::vector<float> silence_;
};

// One serial conversation, with frame-aligned user PCM and its own caches.
// The runtime and its execution context must outlive the conversation.
class Conversation {
public:
    Conversation(ConversationRuntime & model, ConversationOptions options);
    Frame start();
    Frame step(const std::vector<float> & mono_24k);

private:
    Frame emit(const std::vector<float> & hidden);
    std::vector<float> prompt_embeddings();
    void add_projection(float * target, AudioProjection & projection, const std::vector<float> & latent);
    void sample_latents(std::vector<float> & latents);
    void apply_dry(std::vector<float> & logits) const;
    std::string text_delta(int32_t token);

    ConversationRuntime & model_;
    ConversationOptions options_;
    std::unique_ptr<modules::Qwen35DecoderRuntime::DecodeSession> decoder_;
    CodecState live_codec_;
    sampling::HfSamplerScratch sampler_;
    std::mt19937 rng_;
    std::normal_distribution<float> normal_;
    std::vector<int32_t> text_history_;
    std::string pending_text_;
    std::vector<float> previous_latent_;
    int32_t previous_token_ = 0;
    int64_t index_ = 0;
    bool in_text_gap_ = false;
};

}  // namespace engine::community_models::haru
