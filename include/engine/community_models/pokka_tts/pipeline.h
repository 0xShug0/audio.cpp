#pragma once

#include "engine/community_models/pokka_tts/assets.h"
#include "engine/community_models/pokka_tts/flow_lm.h"
#include "engine/community_models/pokka_tts/frontend.h"
#include "engine/community_models/pokka_tts/vocoder.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace engine::community_models::pokka_tts {

struct GenerationOptions {
    float temperature = 0.25F;
    float eos_threshold = -4.0F;
    int64_t min_frames_before_eos = 6;
    int64_t frames_after_eos = 2;
    int64_t max_frames = 0;  // 0: clamp(4 * tokens + 20, 32, 300), as upstream
};

// Upstream's stop rule: the first frame at or after min_frames_before_eos whose
// EOS logit exceeds the threshold triggers, and frames_after_eos more frames follow.
class EosRule {
public:
    explicit EosRule(const GenerationOptions & options) : options_(options) {}
    bool done(int64_t frame) const { return trigger_ && frame >= *trigger_ + options_.frames_after_eos; }
    void observe(int64_t frame, float eos_logit) {
        if (!trigger_ && frame >= options_.min_frames_before_eos && eos_logit > options_.eos_threshold) trigger_ = frame;
    }
    std::optional<int64_t> trigger() const { return trigger_; }

private:
    GenerationOptions options_;
    std::optional<int64_t> trigger_;
};

class Pipeline {
public:
    Pipeline(std::shared_ptr<const PokkaAssets> assets, core::ExecutionContext & execution,
             assets::TensorStorageType storage_type);

    // One chunk: prefix-LM generation with seeded frame noise, then Vocos.
    std::vector<float> synthesize(const std::vector<int32_t> & tokens, const VoiceConditioning & voice,
                                  const GenerationOptions & options, uint32_t seed);

    // Normalized flow LM latents [frames, latent_dim] to Vocos input, in place.
    void denormalize(std::vector<float> & latents) const;

    const EnglishFrontend & frontend() const noexcept { return frontend_; }
    FlowLm & flow_lm() noexcept { return flow_lm_; }
    Vocoder & vocoder() noexcept { return vocoder_; }
    const PokkaAssets & assets() const noexcept { return *assets_; }

private:
    std::shared_ptr<const PokkaAssets> assets_;
    EnglishFrontend frontend_;
    FlowLm flow_lm_;
    Vocoder vocoder_;
    std::vector<float> emb_mean_;
    std::vector<float> emb_std_;
};

int64_t default_max_frames(size_t token_count);

}  // namespace engine::community_models::pokka_tts
