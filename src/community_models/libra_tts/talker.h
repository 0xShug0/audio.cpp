#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/core/attention_fallback.h"
#include "engine/framework/modules/transformers/decoder.h"

#include <functional>

namespace engine::community_models::libra_tts {

struct TalkerConfig {
    modules::DecoderStackConfig talker;
    modules::DecoderStackConfig predictor;
    int64_t vocabulary = 0;
    int64_t codebook_size = 0;
    int64_t groups = 0;
    int32_t eos = 0;
    int32_t pad = 0;
    int32_t suppressed_begin = 0;
    int32_t suppressed_end = 0;
};

struct Prompt {
    std::vector<int32_t> text;
    // A negative value marks a role or style position with no codec embedding.
    std::vector<int32_t> codec;
};

struct Sampling {
    float temperature = 0.5F;
    float sub_temperature = 0.5F;
    float repetition_penalty = 1.05F;
    int64_t top_k = 50;
    int64_t sub_top_k = 50;
    int64_t min_frames = 2;
};

class Talker {
public:
    Talker(core::ExecutionContext &, const assets::TensorSource &, TalkerConfig,
           assets::TensorStorageType, core::AttentionPreference);
    ~Talker();

    using FrameSink = std::function<void(const std::vector<int32_t> &)>;
    void generate(const Prompt &, int64_t frames, uint32_t seed, const Sampling &, const FrameSink &);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}
