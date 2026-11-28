#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace engine::community_models::talkinghead {

// Populate from checkpoint metadata; defaults describe the upstream Student.
struct HubertStudentConfig {
    int64_t d = 512;
    int64_t layers = 4;
    int64_t heads = 8;
    int64_t ff = 2048;
    int64_t past = 20;
    int64_t future = 4;
    int64_t out_dim = 1024;
    assets::TensorStorageType weight_storage = assets::TensorStorageType::Native;
    size_t weight_metadata_bytes = 4 * 1024 * 1024;
    size_t graph_metadata_bytes = 32 * 1024 * 1024;
    size_t graph_nodes = 16384;
};

// One mono waveform, no resampling or amplitude normalization. Returned floats
// are row-major [n25, 1024]. Not concurrently callable. Execution (and its
// backend) must outlive this runtime. A single exact (samples,n25) graph is kept.
class HubertStudentRuntime {
public:
    HubertStudentRuntime(std::shared_ptr<const assets::TensorSource> source,
                         core::ExecutionContext & execution,
                         HubertStudentConfig config);
    ~HubertStudentRuntime();
    HubertStudentRuntime(const HubertStudentRuntime &) = delete;
    HubertStudentRuntime & operator=(const HubertStudentRuntime &) = delete;

    std::vector<float> encode(const std::vector<float> & wav16k, int64_t n25);

    // Past/future context in 25-fps frames, including positional convolution.
    std::pair<size_t, size_t> context_frames() const;

    // Contextual [first_frame, first_frame+frame_count) from the COMPLETE
    // unpadded waveform. Equivalent mathematical context to encode(padded,
    // ceil(samples/640)), where padded ends at total_frames*640+400.
    // Requires frame_count <= 80. One window adds
    // ceil((layers*past/future+15)/2) frame halos. One graph is retained;
    // equal-size interior requests reuse its shape regardless of position or
    // waveform length. Returns frame_count*1024; an empty range returns {}.
    // For rolling input, buffer_first_frame is the global first retained frame;
    // the caller supplies real future context until the final flush.
    std::vector<float> encode_range(const std::vector<float> & waveform,
                                    size_t first_frame, size_t frame_count, size_t buffer_first_frame = 0);

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace engine::community_models::talkinghead
