#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace engine::modules {

enum class CampplusEncoderWeightLayout { Unfused, Fused };
enum class CampplusSegmentMean { ValidFrames, IncludePadding };

struct CampplusEncoderConfig {
    int64_t feat_dim = 80;
    int64_t embedding_size = 192;
    CampplusSegmentMean segment_mean = CampplusSegmentMean::ValidFrames;
    float stats_variance_floor = 0.0F;
    int64_t segment_frames = 100;
};

struct CampplusEncoderOptions {
    assets::TensorStorageType projection_type = assets::TensorStorageType::Native;
    std::string tensor_prefix = "speaker_encoder";
    CampplusEncoderWeightLayout weight_layout = CampplusEncoderWeightLayout::Unfused;
};

struct CampplusEncoderOutputs {
    std::vector<float> embedding;
    int64_t embedding_size = 0;
};

class CampplusEncoderRuntime {
public:
    CampplusEncoderRuntime(const assets::TensorSource & source, const core::ExecutionContext & execution,
                           CampplusEncoderConfig config = {}, CampplusEncoderOptions options = {});
    ~CampplusEncoderRuntime();

    // Time-major filterbanks. Pooling depends on the exact number of frames.
    CampplusEncoderOutputs embed_from_features(const std::vector<float> & features, int64_t frames, int64_t dims) const;
    void release_runtime_graphs();
    size_t cached_graph_count() const;

private:
    struct Weights;
    struct Graph;
    const core::ExecutionContext & execution_;
    CampplusEncoderConfig config_;
    std::unique_ptr<Weights> weights_;
    mutable std::unique_ptr<Graph> graph_;
    mutable std::mutex mutex_;
};

}  // namespace engine::modules
