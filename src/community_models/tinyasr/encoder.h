#pragma once

#include "assets.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/runtime/cache_slots.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine::community_models::tinyasr {

struct EncoderOutput {
    int64_t frames = 0;             // 25 Hz
    std::vector<float> values;      // [frames, encoder dim]
    std::vector<float> projected;   // [frames, joiner dim]
};

// Zipformer2 (icefall) run as one chunk over a whole segment.
class Encoder {
public:
    // Two frames at the lowest frame rate of the encoder: the shared Zipformer convolution rejects a single frame.
    static constexpr int64_t kMinFeatureFrames = 25;

    struct Param {
        core::TensorValue tensor;
        std::vector<float> host;
    };
    using Params = std::unordered_map<std::string, Param>;

    Encoder(const Assets & assets, core::ExecutionContext & execution);
    ~Encoder();

    // features: [frames, 80] log-mel filterbanks. Graphs are kept for the last kCachedGraphs lengths.
    EncoderOutput run(const std::vector<float> & features, int64_t language);

private:
    class Graph;
    static constexpr size_t kCachedGraphs = 2;

    const Config & config_;
    core::ExecutionContext & execution_;
    core::BackendWeightStore store_;
    Params params_;
    std::vector<std::vector<float>> language_embeddings_;
    runtime::CacheSlots<int64_t, std::unique_ptr<Graph>> graphs_;
};

}  // namespace engine::community_models::tinyasr
