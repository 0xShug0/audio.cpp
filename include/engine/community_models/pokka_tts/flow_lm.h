#pragma once

#include "engine/community_models/pokka_tts/assets.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace engine::community_models::pokka_tts {

struct FlowStep {
    std::vector<float> latent;  // next latent, normalized space [latent_dim]
    float eos_logit = 0.0F;
};

// The Pokka flow LM: a prefix-LM transformer (bidirectional over the
// [bos_before_voice | voice | text] prefix, causal over generated frames)
// with gated attention, value residual and sandwich RMSNorms, followed by the
// EOS head and the one-step LSD flow head. Owns its weights, KV cache and
// graphs; the execution context is borrowed. Callers serialize calls.
class FlowLm {
public:
    FlowLm(std::shared_ptr<const PokkaAssets> assets, core::ExecutionContext & execution,
           assets::TensorStorageType storage_type);
    ~FlowLm();
    FlowLm(const FlowLm &) = delete;
    FlowLm & operator=(const FlowLm &) = delete;

    // Writes the prefix into the KV cache and resets the step cursor. The
    // cache is sized for at least max_steps generated frames.
    void prefill(const std::vector<int32_t> & tokens, const std::vector<float> & voice_latents, int64_t max_steps);

    // One generated frame: input_linear(previous) -> transformer -> out_norm,
    // then EOS and next = noise + flow(z, noise). previous is nullptr for the
    // first frame (the learned BOS latent is used).
    FlowStep step(const float * previous, const std::vector<float> & noise);

    // out_norm output of the last step, for parity checks.
    const std::vector<float> & last_hidden() const noexcept;
    int64_t prefix_rows() const noexcept;
    size_t graph_rebuilds() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::community_models::pokka_tts
