#pragma once

#include "engine/community_models/tinyasr/assets.h"
#include "engine/community_models/tinyasr/encoder_kernels.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/execution_context.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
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

    // cpu_repack: on the CPU, keep the quantized matrices in the layouts of ggml's faster matrix kernels.
    Encoder(const Assets & assets, core::ExecutionContext & execution, kernels::Isa isa = kernels::Isa::Off,
            bool cpu_repack = false);
    ~Encoder();

    // features: [frames, 80] log-mel filterbanks. The graph is kept for the last length.
    EncoderOutput run(const std::vector<float> & features, int64_t language);

    // The threads of the following passes on the CPU; a change rebuilds the graph.
    void set_threads(int threads);

    // How many matrices are in a ggml extra buffer, such as CPU_REPACK or AMX.
    size_t repacked_matrices() const { return repacked_matrices_; }

private:
    class Graph;

    core::BackendWeightStore & matrix_store(const core::ExecutionContext & execution,
                                            const assets::TensorMetadata & info);

    const Config & config_;
    core::BackendWeightStore store_;
    std::vector<std::pair<ggml_backend_buffer_type_t, std::unique_ptr<core::BackendWeightStore>>> extra_stores_;
    size_t repacked_matrices_ = 0;
    Params params_;
    std::vector<std::vector<float>> language_embeddings_;
    std::unique_ptr<Graph> graph_;
};

}  // namespace engine::community_models::tinyasr
