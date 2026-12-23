#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/transformers/decoder.h"

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace engine::community_models::voxtream3 {

struct Llama3DecoderConfig {
    std::string prefix;
    int64_t layers;
    int64_t heads;
    int64_t kv_heads;
    int64_t cache_steps;
    int64_t block_steps;
    int64_t batch_size = 2;
};

// Explicit positions, write slots and additive masks support both the phoneme
// look-ahead cache and the temporal prompt-sink policy without changing shared
// decoder behavior. The session retains both prepared shapes and their KV banks.
class Llama3DecoderRuntime {
public:
    Llama3DecoderRuntime(core::ExecutionContext & execution, const assets::TensorSource & source,
                       assets::TensorStorageType storage, Llama3DecoderConfig config);
    std::vector<float> run(const std::vector<float> & embeddings,
                           const std::vector<int32_t> & positions,
                           const std::vector<int32_t> & slots,
                           const std::vector<float> & mask);
    void reset();

private:
    struct GraphInputs {
        core::TensorValue embeddings, positions, slots, mask, output;
        core::PreparedGraph::GraphId id;
        int64_t steps;
    };
    Llama3DecoderConfig config_;
    core::BackendWeightStore store_;
    modules::DecoderStackWeights weights_;
    modules::NormWeights final_norm_;
    std::unique_ptr<core::PreparedGraph> graphs_;
    std::vector<core::TensorValue> keys_, values_;
    std::array<GraphInputs, 2> inputs_;
};

}  // namespace engine::community_models::voxtream3
