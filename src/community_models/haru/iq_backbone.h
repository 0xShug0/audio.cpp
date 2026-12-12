#pragma once

#include "engine/community_models/haru/backbone.h"

namespace engine::community_models::haru {

std::shared_ptr<const assets::TensorSource> iq_attention_source(
    std::shared_ptr<const assets::TensorSource> package, const modules::Qwen35DecoderConfig & config);
void bind_iq_experts(const PackageAssets & package, const IqMoeConfig & moe,
    modules::Qwen35DecoderConfig & config, core::ExecutionContext & execution, std::vector<size_t> cpu_expert_layers = {});
std::vector<float> iq_silence_rows(const PackageAssets & package, const BackboneConfig & config);

}  // namespace engine::community_models::haru
