#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"

#include <array>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace engine::modules::ecapa_tdnn {

enum class CheckpointLayout { Blocks, NamedLayers, SequentialLayers };
enum class Pooling { GlobalContext, Simple, None };
enum class FeatureLayout { ChannelsFirst, TimeFirst };
enum class VarianceFloor { AddEpsilon, Clamp };

struct EcapaConfig {
    int64_t feature_dim = 128;
    int64_t embedding_dim = 0;
    int64_t channels = 512;
    int64_t scale = 8;
    int64_t se_channels = 128;
    int64_t mfa_channels = 1536;
    int64_t attention_channels = 128;
    int64_t input_kernel = 5;
    std::array<int64_t, 3> kernels{3, 3, 3};
    std::array<int64_t, 3> dilations{2, 3, 4};
    Pooling pooling = Pooling::GlobalContext;
    VarianceFloor variance_floor = VarianceFloor::AddEpsilon;
    float stats_eps = 1e-12f;
};

struct EcapaOptions {
    std::string label = "ecapa";
    std::string prefix;
    CheckpointLayout layout = CheckpointLayout::Blocks;
    bool kernel_first = false;  // [K, OC, IC], with singleton K omitted
    assets::TensorStorageType conv_type = assets::TensorStorageType::F32;
    assets::TensorStorageType linear_type = assets::TensorStorageType::F32;
    size_t weight_context_bytes = 4 * 1024 * 1024;
    size_t graph_context_bytes = 32 * 1024 * 1024;
};

class EcapaRuntime {
public:
    EcapaRuntime(const assets::TensorSource & source, core::ExecutionContext & execution,
                 EcapaConfig config, EcapaOptions options, std::set<std::string> * consumed = nullptr);
    ~EcapaRuntime();

    // Compose the unpooled [1, channels, frames] backbone into a caller-owned graph.
    core::TensorValue build_features(core::ModuleBuildContext & ctx, core::TensorValue input) const;
    std::vector<float> embed_features(const std::vector<float> & features, int64_t frames,
                                     FeatureLayout layout = FeatureLayout::ChannelsFirst);
    void release_runtime_graphs();
    size_t cached_graph_count() const noexcept { return graph_ ? 1 : 0; }

private:
    struct Weights;
    struct Graph;
    core::ExecutionContext & execution_;
    EcapaConfig config_;
    EcapaOptions options_;
    std::unique_ptr<Weights> weights_;
    std::unique_ptr<Graph> graph_;
};

}  // namespace engine::modules::ecapa_tdnn
