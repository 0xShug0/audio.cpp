#pragma once

#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/modules/conformer_modules.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/runtime/graph_optimizer.h"
#include "engine/framework/runtime/cache_slots.h"

namespace engine::modules {

// Relative positions are ordered from +(frames-1) through -(frames-1).
// Recurrence preserves the phase accumulation used by streaming encoders.
enum class ConformerPositionMethod { Sinusoidal, Recurrent };

std::vector<float> conformer_relative_positions(int64_t hidden, int64_t frames,
    int64_t max_frames, ConformerPositionMethod method = ConformerPositionMethod::Sinusoidal);

// Streaming and offline graphs can share host tables across shape changes.
// The recurrence starts at the first position, so cache exact lengths.
class ConformerPositionCache {
public:
    ConformerPositionCache() : tables_(4) {}
    const std::vector<float> & get(int64_t hidden, int64_t frames, int64_t max_frames);

private:
    runtime::CacheSlots<std::pair<int64_t, int64_t>, std::vector<float>> tables_;
};

namespace binding {

// Bind the convolution stack. The output projection may include a folded input scale.
void depthwise_subsampling_from_source(core::BackendWeightStore & store, const assets::TensorSource & source,
    DepthwiseConvSubsamplingWeights & weights, const std::string & first,
    const std::vector<std::pair<std::string, std::string>> & stages, int64_t channels, int64_t kernel,
    assets::TensorStorageType storage);

// Checkpoint suffixes relative to one biased, batch-normalized Conformer block.
struct RelativeConformerNames {
    std::string norm_ff1, norm_attention, norm_ff2;
    std::string ff1, ff2;
    std::string query, key, value, output, position, bias_u, bias_v;
    std::string pointwise_in, depthwise, batch_norm, pointwise_out;
};

RelativeConformerBlockWeights relative_conformer_from_source(core::BackendWeightStore & store,
    const assets::TensorSource & source, const std::string & prefix, const RelativeConformerNames & names,
    int64_t hidden, int64_t heads, int64_t intermediate, int64_t kernel,
    assets::TensorStorageType matrix, assets::TensorStorageType convolution);

}  // namespace binding

struct RotaryConformerConfig {
    int64_t features = 0;
    int64_t hidden_size = 0;
    int64_t intermediate_size = 0;
    int64_t heads = 0;
    int64_t conv_kernel = 0;
    int64_t subsampling_kernel = 0;
    float rope_theta = 10000.0f;
    int64_t padded_head_dim = 0;
    ScaledDotProductAttentionLowering attention =
        ScaledDotProductAttentionLowering::Flash;
};

struct RotaryConformerLayerWeights {
    NormWeights ffn1_norm, attention_norm, conv_norm, ffn2_norm, output_norm;
    LinearWeights ffn1_in, ffn1_out, ffn2_in, ffn2_out;
    LinearWeights query, key, value, attention_out;
    LinearWeights pointwise_in, pointwise_out;
    DepthwiseConv1dWeights depthwise;
    NormWeights depthwise_norm;
};

struct RotaryConformerWeights {
    Conv1dWeights subsampling1, subsampling2;
    std::vector<RotaryConformerLayerWeights> layers;
};

struct ConformerEncoderInputs {
    // The runtime precomputes per-layer projections when no inline table is supplied.
    std::optional<core::TensorValue> positions;
    std::optional<core::TensorValue> attention_mask;
    std::optional<core::TensorValue> keep_mask;
};

// Stacks are also usable in a larger graph without owning any execution state.
class ConformerEncoderModule {
public:
    static core::TensorValue build(core::ModuleBuildContext & ctx, core::TensorValue x,
        const ConformerBlockConfig & config, const std::vector<RelativeConformerBlockWeights> & layers,
        const ConformerEncoderInputs & inputs, const std::vector<core::TensorValue> & projected_positions);

    // [batch, mel, time] with two stride-2 convolutions and pre-projection rotary attention.
    static core::TensorValue build(core::ModuleBuildContext & ctx, const core::TensorValue & features,
        const core::TensorValue & positions, const RotaryConformerConfig & config,
        const RotaryConformerWeights & weights);
};

// One reusable encoder shape. A model may keep multiple instances for its own
// capacity buckets or streaming states. Append task heads before prepare().
// Execution context and external weights must outlive the prepared graph.
class ConformerEncoderRuntime {
public:
    ConformerEncoderRuntime(const core::ExecutionContext & execution, core::PreparedGraphConfig config);
    core::ModuleBuildContext & context() { return graph_.build_context(); }
    ggml_cgraph * graph() const { return graph_.graph(); }
    size_t workspace_bytes() const { return graph_.workspace_bytes(); }

    // Specialized attention blocks can use the same one-shot position projection.
    core::TensorValue project_positions(const core::TensorValue & weight, int64_t key_frames);
    core::TensorValue build_relative(core::TensorValue x, const ConformerBlockConfig & config,
        const std::vector<RelativeConformerBlockWeights> & layers, const ConformerEncoderInputs & inputs);
    void prepare(const core::TensorValue & output,
        const std::optional<runtime::GraphOptimizationOptions> & optimization = std::nullopt);
    void prepare(const std::optional<runtime::GraphOptimizationOptions> & optimization = std::nullopt);
    void initialize_positions(const std::vector<float> & table);
    void compute() { graph_.compute(); }
    void reset();

private:
    core::PreparedGraph graph_;
    std::vector<core::TensorValue> projections_, destinations_;
    std::optional<runtime::GraphOptimizationOptions> optimization_;
};

}  // namespace engine::modules
