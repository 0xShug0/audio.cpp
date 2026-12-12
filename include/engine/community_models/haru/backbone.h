#pragma once

#include "engine/framework/modules/transformers/qwen35_decoder_runtime.h"

#include <array>
#include <cstddef>
#include <optional>
#include <vector>

namespace engine::community_models::haru {

struct PackageAssets;

struct IqMoeConfig {
    int64_t experts;
    int64_t selected;
    int64_t expert_width;
    int64_t shared_width;
};

struct BackboneConfig {
    modules::Qwen35DecoderConfig decoder;
    // Fixed order used by the Haru silence decision and the packaged output rows.
    std::array<int32_t, 2> silence_token_ids;
    std::optional<int32_t> eos_token_id;
    std::optional<IqMoeConfig> iq_moe;
};

class Backbone {
public:
    Backbone(const PackageAssets & package, core::ExecutionContext & execution,
        assets::TensorStorageType storage, std::vector<size_t> cpu_expert_layers = {});

    std::vector<float> token_embeddings(const std::vector<int32_t> & tokens);
    std::unique_ptr<modules::Qwen35DecoderRuntime::DecodeSession> create_session(int64_t capacity);
    std::vector<float> logits(const std::vector<float> & hidden);
    std::array<float, 2> silence_logits(const std::vector<float> & hidden) const;

private:
    BackboneConfig config_;
    std::vector<float> silence_rows_;
    modules::Qwen35DecoderRuntime runtime_;
};

}  // namespace engine::community_models::haru
