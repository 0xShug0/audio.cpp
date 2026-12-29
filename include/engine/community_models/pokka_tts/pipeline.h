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

// Per-frame values of one synthesized chunk, for parity checks.
struct ChunkTrace {
    std::vector<float> noise;    // [frames, latent_dim]
    std::vector<float> hidden;   // [frames, d_model] out_norm output
    std::vector<float> eos;      // [frames]
    std::vector<float> latents;  // [frames, latent_dim] denormalized
    std::optional<int64_t> eos_frame;
};

class Pipeline {
public:
    Pipeline(std::shared_ptr<const PokkaAssets> assets, core::ExecutionContext & execution,
             assets::TensorStorageType storage_type);

    // One chunk: prefix-LM generation then Vocos. A non-null noise holds
    // [frames, latent_dim] values that replace the seeded frame noise.
    std::vector<float> synthesize(const std::vector<int32_t> & tokens, const std::vector<float> & voice_latents,
                                  const GenerationOptions & options, uint32_t seed, ChunkTrace * trace = nullptr,
                                  const std::vector<float> * noise = nullptr);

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
