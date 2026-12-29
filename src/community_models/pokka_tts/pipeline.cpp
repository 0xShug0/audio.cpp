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

std::vector<float> Pipeline::synthesize(const std::vector<int32_t> & tokens, const std::vector<float> & voice_latents,
                                        const GenerationOptions & options, uint32_t seed, ChunkTrace * trace,
                                        const std::vector<float> * noise) {
    const auto & a = assets_->arch;
    const int64_t max_frames = options.max_frames > 0 ? options.max_frames : default_max_frames(tokens.size());
    if (noise != nullptr && noise->size() < static_cast<size_t>(a.latent_dim))
        throw std::invalid_argument("pokka_tts noise override holds no frame");
    const auto lm_start = std::chrono::steady_clock::now();
    flow_lm_.prefill(tokens, voice_latents, max_frames);
    debug::timing_log_scalar("pokka_tts.prefill_ms", debug::elapsed_ms(lm_start));

    FrameNoise rng(seed);
    const float std_dev = std::sqrt(std::max(options.temperature, 0.0F));
    std::vector<float> frame_noise(static_cast<size_t>(a.latent_dim));
    std::vector<float> latents;
    std::vector<float> previous;
    std::optional<int64_t> trigger;
    if (trace) *trace = {};
    for (int64_t frame = 0; frame < max_frames; ++frame) {
        if (trigger && frame >= *trigger + options.frames_after_eos) break;
        if (noise != nullptr) {
            const size_t offset = static_cast<size_t>(frame * a.latent_dim);
            if (offset + frame_noise.size() > noise->size()) break;
            std::copy_n(noise->begin() + static_cast<std::ptrdiff_t>(offset), frame_noise.size(), frame_noise.begin());
        } else {
            rng.fill(frame_noise.data(), frame_noise.size(), std_dev);
        }
        auto step = flow_lm_.step(previous.empty() ? nullptr : previous.data(), frame_noise);
        if (trace) {
            trace->noise.insert(trace->noise.end(), frame_noise.begin(), frame_noise.end());
            trace->hidden.insert(trace->hidden.end(), flow_lm_.last_hidden().begin(), flow_lm_.last_hidden().end());
            trace->eos.push_back(step.eos_logit);
        }
        latents.insert(latents.end(), step.latent.begin(), step.latent.end());
        previous = std::move(step.latent);
        if (!trigger && frame >= options.min_frames_before_eos && step.eos_logit > options.eos_threshold) trigger = frame;
    }
    const int64_t frames = static_cast<int64_t>(latents.size()) / a.latent_dim;
    debug::timing_log_scalar("pokka_tts.frames", static_cast<double>(frames));
    debug::timing_log_scalar("pokka_tts.flow_lm_ms", debug::elapsed_ms(lm_start));
    for (int64_t f = 0; f < frames; ++f) {
        for (int64_t c = 0; c < a.latent_dim; ++c) {
            auto & value = latents[static_cast<size_t>(f * a.latent_dim + c)];
            value = value * emb_std_[static_cast<size_t>(c)] + emb_mean_[static_cast<size_t>(c)];
        }
    }
    if (trace) {
        trace->latents = latents;
        trace->eos_frame = trigger;
    }
    const auto vocos_start = std::chrono::steady_clock::now();
    auto audio = vocoder_.decode(latents);
    debug::timing_log_scalar("pokka_tts.vocos_ms", debug::elapsed_ms(vocos_start));
    return audio;
}

}  // namespace engine::community_models::pokka_tts
