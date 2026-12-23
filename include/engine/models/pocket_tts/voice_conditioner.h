#pragma once

#include "engine/models/pocket_tts/types.h"
#include "engine/models/pocket_tts/flow_lm.h"
#include "engine/framework/codecs/mimi_codec_runtime.h"

#include "ggml-backend.h"

#include <cstddef>

namespace engine::models::pocket_tts {

struct PocketTTSAssets;
struct PocketTTSBackendWeights;

struct MimiPromptEmbedding {
    std::vector<float> values;
    int64_t frames = 0;
};

struct VoiceConditioningResult {
    VoiceConditioningPlan plan;
    FlowLMState acoustic_state;
};

class VoiceConditioner {
public:
    explicit VoiceConditioner(FlowLMConfig flow_config = {});

    VoiceConditioningResult prepare(
        const VoiceConditioningPlan & plan,
        const PocketTTSAssets & manifest,
        const PocketTTSBackendWeights & weights,
        const core::ExecutionContext & execution,
        size_t mimi_encoder_graph_context_bytes,
        size_t flow_weights_view_context_bytes,
        size_t flow_step_graph_context_bytes) const;

private:
    FlowLM flow_lm_;
    mutable std::unique_ptr<codecs::MimiEncoderRuntime> mimi_encoder_;
};

}  // namespace engine::models::pocket_tts
