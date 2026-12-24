#pragma once

#include "engine/models/neutts_mini/assets.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/linear_module.h"
#include <gguf.h>

namespace engine::models::neutts_mini {

// Mini 1 conditions on 512-D voice frames and autoregresses in a 96-D subspace.
class FrameSpace {
public:
    FrameSpace(const assets::TensorSource & source, const gguf_context * metadata);
    std::vector<float> encode(const std::vector<float> & voice) const;
    std::vector<float> decode(const std::vector<float> & generated) const;

private:
    friend struct DecoderWeights;
    std::vector<float> mean_, down_, up_;
    std::vector<double> gain_, offset_;
    std::vector<float> decode_weight_, decode_bias_;
    float scale_;
};

std::vector<float> prepare_reference(const std::vector<float> & samples);

class VoiceEncoder {
public:
    VoiceEncoder(const core::ExecutionContext &, const assets::TensorSource &);
    std::vector<float> encode(const std::vector<float> & mono);

private:
    void prepare(int64_t frames);
    EncoderWeights weights_;
    core::PreparedGraph graph_;
    core::TensorValue input_, positions_, mask_, output_;
    int64_t prepared_frames_ = 0;
};

class Decoder {
public:
    Decoder(const core::ExecutionContext & execution, const assets::TensorSource & source, const FrameSpace & space);
    void reset();
    using History = std::vector<std::vector<float>>;
    void prime(const std::vector<float> & frames, History & history);
    static constexpr int block_frames = 32;
    void decode(const float * frame, float * audio, int count = 1);
    void decode_generated(const float * frame, float * audio, int count);

private:
    DecoderWeights weights_;
    core::PreparedGraph graph_;
    struct Plan {
        core::PreparedGraph::GraphId id;
        core::TensorValue input, output, positions, mask;
    };
    std::array<Plan, 6> plans_, generated_plans_;
    int32_t position_ = 0;
    std::vector<core::TensorValue> state_;

    void build(Plan & plan, int count, bool generated);
    void decode(const float * frame, float * audio, int count, bool generated);
};

} // namespace engine::models::neutts_mini
