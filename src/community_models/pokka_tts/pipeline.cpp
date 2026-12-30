#include "engine/community_models/pokka_tts/pipeline.h"

#include "engine/community_models/pokka_tts/noise.h"
#include "engine/framework/debug/profiler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace engine::community_models::pokka_tts {

int64_t default_max_frames(size_t token_count) {
    // Upstream default_chunk_max_steps: 80 ms per frame, bounded runaway generation.
    return std::clamp<int64_t>(static_cast<int64_t>(token_count) * 4 + 20, 32, 300);
}

Pipeline::Pipeline(std::shared_ptr<const PokkaAssets> assets, core::ExecutionContext & execution,
                   assets::TensorStorageType storage_type)
    : assets_(assets), frontend_(*assets), flow_lm_(assets, execution, storage_type),
      vocoder_(assets, execution, storage_type) {
    const auto latent = std::vector<int64_t>{assets_->arch.latent_dim};
    emb_mean_ = assets_->backbone_weights->require_f32("emb_mean", latent);
    emb_std_ = assets_->backbone_weights->require_f32("emb_std", latent);
}

void Pipeline::denormalize(std::vector<float> & latents) const {
    const auto width = static_cast<size_t>(assets_->arch.latent_dim);
    for (size_t i = 0; i < latents.size(); ++i) latents[i] = latents[i] * emb_std_[i % width] + emb_mean_[i % width];
}

std::vector<float> Pipeline::synthesize(const std::vector<int32_t> & tokens, const VoiceConditioning & voice,
                                        const GenerationOptions & options, uint32_t seed) {
    const auto & a = assets_->arch;
    const int64_t max_frames = options.max_frames > 0 ? options.max_frames : default_max_frames(tokens.size());
    const auto lm_start = std::chrono::steady_clock::now();
    flow_lm_.prefill(tokens, voice, max_frames);
    debug::timing_log_scalar("pokka_tts.prefill_ms", debug::elapsed_ms(lm_start));

    FrameNoise rng(seed);
    const float std_dev = std::sqrt(std::max(options.temperature, 0.0F));
    std::vector<float> noise(static_cast<size_t>(a.latent_dim));
    std::vector<float> latents;
    latents.reserve(static_cast<size_t>(max_frames * a.latent_dim));
    EosRule eos(options);
    for (int64_t frame = 0; frame < max_frames && !eos.done(frame); ++frame) {
        rng.fill(noise.data(), noise.size(), std_dev);
        const auto step = flow_lm_.step(frame == 0 ? nullptr : latents.data() + (frame - 1) * a.latent_dim, noise);
        latents.insert(latents.end(), step.latent.begin(), step.latent.end());
        eos.observe(frame, step.eos_logit);
    }
    debug::timing_log_scalar("pokka_tts.frames", static_cast<double>(latents.size() / static_cast<size_t>(a.latent_dim)));
    debug::timing_log_scalar("pokka_tts.flow_lm_ms", debug::elapsed_ms(lm_start));
    denormalize(latents);
    const auto vocos_start = std::chrono::steady_clock::now();
    auto audio = vocoder_.decode(latents);
    debug::timing_log_scalar("pokka_tts.vocos_ms", debug::elapsed_ms(vocos_start));
    return audio;
}

}  // namespace engine::community_models::pokka_tts
