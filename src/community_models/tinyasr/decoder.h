#pragma once

#include "assets.h"
#include "encoder.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/decoders/tdt_decoder_core.h"

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <optional>
#include <utility>
#include <vector>

namespace engine::community_models::tinyasr {

struct DecodedSegment {
    std::vector<int32_t> tokens;
    std::vector<int32_t> frames;     // 25 Hz encoder frame of each token
    std::vector<int32_t> durations;  // encoder frames until the next step
    float end_of_utterance = 0.0F;   // logit; positive: the utterance is complete
};

// TDT transducer: a two-token stateless predictor with a gated LSTM branch, a joiner with separate token and duration
// outputs, and the end-of-utterance head that reads the last encoder frames and the last predictor output.
class Decoder final : private decoders::TdtDecoderCore {
public:
    // The graphs process one vector at a time and run on the CPU context given here.
    Decoder(const Assets & assets, const core::ExecutionContext & cpu);

    DecodedSegment decode(const EncoderOutput & encoded, int64_t language, int64_t beams = 1);

    // After a forced cut the utterance goes on: later calls start from the predictor state the last call ended with.
    void keep_state() { carried_ = state_; }
    void drop_state() { carried_.reset(); }

    [[nodiscard]] bool has_end_of_utterance() const { return has_end_; }

    // Parity probes: called with "predictor" after every predictor step and "joint" after every joiner step.
    using Observer = std::function<void(const char * name, const std::vector<float> & values)>;
    void observe(Observer observer) { observer_ = std::move(observer); }

private:
    struct State {
        int32_t token = 0;
        std::vector<float> hidden;
        std::vector<float> cell;
        std::vector<float> predicted;
        std::vector<float> projected;  // predicted, in the joiner's space
    };

    // The joiner of one language: only the rows of the tokens allowed for it.
    struct Joiner {
        core::PreparedGraph::GraphId graph = 0;
        core::TensorValue encoder, predictor;
        std::optional<core::TensorValue> durations;
        std::vector<std::pair<int64_t, core::TensorValue>> tokens;  // first token of the range, its scores
    };

    void reset_state() override;
    void predict_start(int32_t blank_id) override;
    void predict_token(int32_t token_id) override;
    decoders::TdtJointStep joint_step_argmax(const float * encoder_frame) override;
    decoders::TdtPredictorStateSnapshot snapshot_state() const override;
    void restore_state(const decoders::TdtPredictorStateSnapshot & snapshot) override;

    void build_predictor(const Assets & assets);
    void build_recurrent_branch(const assets::TensorSource & source);
    void build_joiners(const Assets & assets);
    void build_end_of_utterance(const Assets & assets);
    core::TensorValue input(std::initializer_list<int64_t> dims);
    void output(core::PreparedGraph::GraphId graph, const core::TensorValue & tensor);
    void joint(const float * encoder_frame, const std::vector<float> & predicted);
    template <typename Function>
    void for_each_allowed(const Function & function) const;
    DecodedSegment decode_greedy(const EncoderOutput & encoded);
    DecodedSegment decode_beam(const EncoderOutput & encoded, int64_t beams);
    float end_of_utterance(const EncoderOutput & encoded);

    const Config & config_;
    std::vector<bool> banned_;
    std::vector<float> embedding_;
    std::vector<float> context_kernel_;
    bool recurrent_ = false;
    std::vector<int32_t> durations_;
    std::vector<float> language_embedding_;  // decoder_dim values per language; empty when the pack has none
    int64_t language_ = 0;
    core::BackendWeightStore weights_;
    core::PreparedGraph graph_;
    std::vector<Joiner> joiners_;  // one per language
    bool has_end_ = false;
    core::PreparedGraph::GraphId end_ = 0;

    core::TensorValue embedded_in_, context_in_, hidden_in_, cell_in_;
    core::TensorValue hidden_out_, cell_out_, predicted_out_, projected_out_;
    core::TensorValue end_frames_in_, end_mask_in_, end_predicted_in_, end_out_;

    State state_;
    std::optional<State> carried_;
    const Joiner * joiner_ = nullptr;  // of the current language
    std::vector<float> token_scores_;  // by token; -infinity for the tokens that are not allowed
    std::vector<float> duration_scores_;
    Observer observer_;
};

}  // namespace engine::community_models::tinyasr
