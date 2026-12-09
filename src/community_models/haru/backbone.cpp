#include "engine/community_models/haru/backbone.h"

#include "engine/community_models/haru/assets.h"
#include "iq_backbone.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace engine::community_models::haru {
namespace {

const BackboneConfig & require_backbone_config(const PackageAssets & package, assets::TensorStorageType storage) {
    if (!package.backbone || !package.weights) {
        throw std::invalid_argument("Haru requires a supported 4B or IQ 122B package");
    }
    if (package.backbone->iq_moe && storage != assets::TensorStorageType::Native) {
        throw std::invalid_argument("Haru IQ 122B uses native expert and backbone weights");
    }
    return *package.backbone;
}

modules::Qwen35DecoderConfig decoder_config(const PackageAssets & package, const BackboneConfig & config,
    core::ExecutionContext & execution, std::vector<size_t> cpu_expert_layers) {
    auto decoder = config.decoder;
    if (config.iq_moe) {
        bind_iq_experts(package, *config.iq_moe, decoder, execution, std::move(cpu_expert_layers));
    } else if (!cpu_expert_layers.empty()) {
        throw std::invalid_argument("Haru CPU expert placement requires an IQ 122B package");
    }
    return decoder;
}

constexpr size_t mib = 1024 * 1024;

}  // namespace

Backbone::Backbone(const PackageAssets & package, core::ExecutionContext & execution,
    assets::TensorStorageType storage, std::vector<size_t> cpu_expert_layers)
    : config_(require_backbone_config(package, storage)),
      silence_rows_(config_.iq_moe ? iq_silence_rows(package, config_) :
          package.weights->require_f32("output_silent", {2, config_.decoder.hidden_size})),
      runtime_(config_.iq_moe ? iq_attention_source(package.weights, config_.decoder) : package.weights,
          decoder_config(package, config_, execution, std::move(cpu_expert_layers)), execution,
          512 * mib, 128 * mib, storage) {}

std::vector<float> Backbone::token_embeddings(const std::vector<int32_t> & tokens) {
    if (std::any_of(tokens.begin(), tokens.end(), [this](int32_t token) {
            return token < 0 || token >= config_.decoder.vocab_size;
        })) {
        throw std::invalid_argument("Haru token ID is outside the vocabulary");
    }
    return runtime_.token_embedding(tokens);
}

std::unique_ptr<modules::Qwen35DecoderRuntime::DecodeSession> Backbone::create_session(int64_t capacity) {
    return runtime_.create_independent_decode_session(capacity);
}

std::vector<float> Backbone::logits(const std::vector<float> & hidden) {
    return runtime_.lm_head(hidden);
}

std::array<float, 2> Backbone::silence_logits(const std::vector<float> & hidden) const {
    if (hidden.size() != static_cast<size_t>(config_.decoder.hidden_size)) {
        throw std::invalid_argument("Haru silence logits require one hidden frame");
    }
    const auto first = silence_rows_.begin();
    return {std::inner_product(hidden.begin(), hidden.end(), first, 0.0F),
            std::inner_product(hidden.begin(), hidden.end(), first + config_.decoder.hidden_size, 0.0F)};
}

}  // namespace engine::community_models::haru
