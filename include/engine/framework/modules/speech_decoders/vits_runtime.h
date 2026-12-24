#pragma once

#include "engine/framework/modules/vocoders/hifigan_vocoder.h"
#include "engine/framework/runtime/session.h"

#include <functional>
#include <optional>

namespace engine::modules {

struct VitsWeightBinding {
    std::string encoder = "enc_p";
    std::string duration = "dp";
    std::string flow = "flow";
    std::string vocoder = "dec";
};

struct VitsStochasticDuration {
    // Checkpoint indices in inverse evaluation order, excluding flips and the final affine.
    std::vector<int> inverse_flows;
    std::vector<int> dilations;
    int spline_bins = 10;
    float affine_mean = 0;
    float affine_scale = 1;
};

struct VitsConfig {
    VitsWeightBinding binding;
    int encoder_kernel = 3;
    int duration_kernel = 3;
    int flow_kernel = 5;
    int64_t vocab_size = 0;
    int64_t sample_rate = 0;
    int64_t inter_channels = 0;
    int64_t hidden_channels = 0;
    int64_t filter_channels = 0;
    int64_t duration_channels = 0;
    int64_t attention_heads = 0;
    int64_t encoder_layers = 0;
    int64_t flow_layers = 4;
    int64_t flow_count = 4;
    int64_t upsample_initial_channels = 0;
    std::vector<int64_t> upsample_rates;
    std::vector<int64_t> upsample_kernel_sizes;
    std::vector<int64_t> resblock_kernel_sizes;
    std::vector<std::vector<int64_t>> resblock_dilations;
    HifiGanResBlockKind resblock_kind = HifiGanResBlockKind::PairedConv;
    std::optional<VitsStochasticDuration> stochastic_duration;
    bool cpu_pointwise_matmul = true;
};

struct VitsGenerationOptions {
    float speaking_rate = 1.0F;
    float variation = 0.667F;
    float duration_variation = 0.8F;
    uint32_t seed = 0;
};

struct VitsExecutionPlan {
    std::optional<core::BackendType> duration_encoder;
    std::optional<core::BackendType> duration_flows;
    // A fixed-width encoder can decline a sequence outside its supported bins.
    std::function<bool(const std::vector<int32_t> &, std::vector<float> &, std::vector<float> &)> encode;
    // Replaces the entire inverse flow and vocoder stage.
    std::function<std::vector<float>(const float *, int64_t, int64_t)> decode;
};

class VitsRuntime {
public:
    VitsRuntime(const assets::TensorSource & source, VitsConfig config, const core::ExecutionContext & execution,
                VitsExecutionPlan plan, std::string label);
    ~VitsRuntime();
    size_t cached_graph_count() const;
    void release_runtime_graphs();
    runtime::AudioBuffer synthesize(const std::vector<int32_t> & tokens, const VitsGenerationOptions & options);

private:
    struct State;
    std::unique_ptr<State> state_;
};

void apply_vits_edge_fade(std::vector<float> & samples, int sample_rate, float milliseconds = 5.0F);

}  // namespace engine::modules
