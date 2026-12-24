#pragma once

#include "engine/models/neutts_mini/codec.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/transformers/transformer_blocks.h"
#include "engine/framework/runtime/kv_cache.h"
#include <array>
#include <functional>

namespace engine::models::neutts_mini {

struct InputToken {
    int32_t id;
    const float * frame = nullptr;
    static constexpr int bos = -2;
};

class Backbone {
public:
    Backbone(const core::ExecutionContext &, const BackboneWeights &, int capacity);
    void reset();
    void prefill_text(const std::vector<int32_t> & ids, float * condition);
    std::vector<float> text_attention(const std::vector<int32_t> & ids, const std::vector<float> & frames);
    void prefill(int lane, const InputToken * tokens, int count, float * condition);
    void decode(InputToken token, int forced_id, float * conditions);

private:
    enum class Mode { Text, Voice, Decode, Alignment };
    struct Step {
        core::TensorValue ids, frames, offsets, positions, rows, mask, output;
        core::PreparedGraph::GraphId id = 0;
        Mode mode = Mode::Alignment;
    };
    const BackboneWeights & weights_;
    core::PreparedGraph graph_;
    runtime::TransformerBatchedKVCache cache_;
    struct Prefill {
        Step single, few, bulk;
    };
    std::array<Prefill, 2> prefill_, short_prefill_;
    struct DecodeBucket {
        int context;
        Step single, with_boundary;
    };
    std::vector<DecodeBucket> decode_;
    std::vector<ggml_fp16_t> mask_;
    std::unique_ptr<core::PreparedGraph> alignment_;
    Step align_{};
    std::vector<int32_t> text_prefix_;
    std::array<core::TensorValue, 2> probabilities_;
    void build(core::PreparedGraph &, Step &, int count, int64_t context);
    void run(const Step &, const InputToken *, int used);
};

class FlowHead {
public:
    FlowHead(const core::ExecutionContext & execution, const assets::TensorSource & source);
    void sample(const float * condition, const float * noise, float * frame);

private:
    FlowWeights weights_;
    core::PreparedGraph graph_;
    core::TensorValue condition_, noise_, frame_;
};

class Generator {
public:
    Generator(const core::ExecutionContext &, const assets::TensorSource &, const FrameSpace &);
    VoicePrompt align(const ReferenceText & text, std::vector<float> frames);
    using OnFrame = std::function<void(const float *, int leading_ticks)>;
    std::vector<std::pair<double, double>> generate(const Prompt &, const std::vector<int32_t> & events,
                                                    const std::vector<float> & reference, uint64_t seed,
                                                    const OnFrame &);

private:
    const FrameSpace & space_;
    BackboneWeights weights_;
    Backbone backbone_;
    FlowHead flow_;
};

} // namespace engine::models::neutts_mini
