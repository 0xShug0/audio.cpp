#pragma once

#include <array>
#include <optional>

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/conditioning_modules.h"
#include "engine/framework/modules/feed_forward_modules.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/positional_modules.h"

#include <string>
#include <vector>

namespace engine::modules {

enum class DitModulation { None, PerLayer, SharedTable, AdaptiveRms };
enum class DitProjectionType { Native, Bf16Autocast };
enum class DitInputEmbedding { Configured, None };
enum class DitQKNorm { None, Heads, Projection };
enum class DitResidualGate { Linear, SigmoidOneMinus };
enum class DitNormalization { Layer, Rms, None };
enum class DitFeedForward { Gelu, SwiGlu };
enum class DitEmbeddingActivation { Silu, Gelu };

struct DitAttentionConfig {
    int64_t heads = 0;
    int64_t kv_heads = 0;
    int64_t head_dim = 0;
    DitQKNorm qk_norm = DitQKNorm::None;
    float norm_eps = 1e-6f;
    RoPEConfig rotary;
    ScaledDotProductAttentionLowering lowering = ScaledDotProductAttentionLowering::Flash;
    bool differential = false;
    ggml_prec precision = GGML_PREC_F32;
    // F32 binds separate query weights as F32 and preserves F32 projection inputs.
    ggml_prec query_projection_precision = GGML_PREC_DEFAULT;
};

struct DitConfig {
    int64_t input_channels = 0;
    int64_t output_channels = 0;
    int64_t hidden_size = 0;
    int64_t intermediate_size = 0;
    int64_t layers = 0;
    float norm_eps = 1e-6f;
    DitModulation modulation = DitModulation::None;
    DitProjectionType projection_type = DitProjectionType::Native;
    ggml_prec projection_precision = GGML_PREC_DEFAULT;
    DitResidualGate residual_gate = DitResidualGate::Linear;
    DitNormalization normalization = DitNormalization::Layer;
    // Unset inherits normalization; None passes the residual directly to cross-attention.
    std::optional<DitNormalization> cross_normalization;
    // Add the stack's initial hidden state after these one-based layer indices.
    std::vector<int64_t> residual_layers;
    DitFeedForward feed_forward = DitFeedForward::Gelu;
    GeluApproximation gelu_approximation = GeluApproximation::Tanh;
    DitAttentionConfig self_attention;
    DitAttentionConfig cross_attention;
    // Explicit cross-attention RoPE; cross_attention.rotary keeps its previous ignored behavior.
    std::optional<RoPEConfig> cross_rotary;
    int64_t context_dim = 0;
    int64_t global_dim = 0;
    int64_t memory_tokens = 0;
    int64_t local_condition_dim = 0;
    int64_t time_features = 0;
    DitEmbeddingActivation context_activation = DitEmbeddingActivation::Silu;
    // Grouped positional convolutions are causal, stride one, with Mish between stages.
    int64_t position_kernel = 0;
    int64_t position_groups = 1;
    bool additive_frame_conditioning = false;
    // Prepend the projected timestep + global condition as one hidden token.
    // This token participates in self-attention and is removed before output.
    // DitRuntime exposes this composition through prepare_conditioning and
    // predict/predict_cfg/sample, rather than its hidden-token sequence API.
    bool prepend_condition_token = false;
    // None accepts already-embedded tokens with width hidden_size.
    DitInputEmbedding input_embedding = DitInputEmbedding::Configured;
};

// Checkpoint naming belongs to binding, not architecture or graph dispatch.
// Empty names denote absent parameters. {layer} is expanded by the loader.
struct DitLinearNames { std::string weight, bias; };
struct DitNormNames { std::string weight, bias; };
struct DitAttentionNames {
    DitLinearNames query, key, value, output;
    DitLinearNames qkv, kv;
    DitNormNames query_norm, key_norm;
    std::vector<DitLinearNames> qkv_parts{};
};
struct DitLayerNames {
    DitNormNames self_norm, cross_norm, feed_forward_norm;
    DitAttentionNames self_attention, cross_attention;
    DitLinearNames feed_forward_in, feed_forward_out;
    DitLinearNames modulation;
    std::vector<DitLinearNames> local_embedding;
    std::string modulation_table;
    DitLinearNames self_scale{}, feed_forward_scale{};
};
struct DitWeightNames {
    DitLinearNames input, output, preprocess, postprocess;
    std::vector<DitLinearNames> time_embedding, context_embedding, global_embedding, duration_embedding;
    DitLinearNames time_modulation, final_modulation;
    std::string final_modulation_table;
    std::string memory_tokens;
    std::vector<DitLinearNames> global_modulation;
    std::vector<DitLinearNames> position_convolutions;
    DitLayerNames layer;
    // The final affine head's source rows are either [scale,shift] or [shift,scale].
    // This is a checkpoint binding convention; blocks always use named planes.
    std::array<int, 6> modulation_planes{0, 1, 2, 3, 4, 5};
    int final_shift_plane = 0;
    int final_scale_plane = 1;
    std::vector<DitLinearNames> input_embedding{}, output_embedding{}, frame_embedding{};
    // Optional learned Fourier frequencies [time_features/2, 1].
    std::string time_frequencies;
    // Optional checkpoint inverse RoPE frequencies [self_attention.rotary.dimensions/2].
    std::string rotary_inv_frequencies;
};

struct DitAttentionWeights {
    LinearWeights query, key, value, output, qkv, kv;
    NormWeights query_norm, key_norm;
    core::TensorValue rope_frequency_factors{};
};
struct DitLayerWeights {
    NormWeights self_norm, cross_norm, feed_forward_norm;
    DitAttentionWeights self_attention, cross_attention;
    LinearWeights feed_forward_in, feed_forward_out, modulation;
    std::vector<LinearWeights> local_embedding;
    core::TensorValue modulation_table;
    LinearWeights self_scale{}, feed_forward_scale{};
};
struct DitWeights {
    LinearWeights input, output, preprocess, postprocess;
    std::vector<LinearWeights> time_embedding, context_embedding, global_embedding, duration_embedding;
    LinearWeights time_modulation, final_modulation;
    core::TensorValue final_modulation_table, memory_tokens;
    std::vector<LinearWeights> global_modulation;
    std::vector<Conv1dWeights> position_convolutions;
    std::vector<DitLayerWeights> layers;
    std::array<int, 6> modulation_planes{0, 1, 2, 3, 4, 5};
    int final_shift_plane = 0;
    int final_scale_plane = 1;
    std::vector<LinearWeights> input_embedding{}, output_embedding{}, frame_embedding{};
};

DitWeights load_dit_weights(core::BackendWeightStore & store,
    const assets::TensorSource & source, const DitConfig & config,
    const DitWeightNames & names, assets::TensorStorageType storage, core::BackendType backend);

struct DitContextKV { core::TensorValue key, value, differential_key; };
struct DitSelfCacheInputs {
    // Head-major prefix views; destinations are flat B,T,H,D banks.
    std::vector<DitContextKV> prefix, destination;
    core::TensorValue slots;
    int64_t append_tokens = 0;
    std::optional<ggml_type> storage_type;
};
struct DitForwardInputs {
    // Canonical logical layouts are B,T,C and B,F (time/global features).
    core::TensorValue latent, time, context, global, positions, value_mask, local_condition;
    core::TensorValue duration, time_condition, duration_condition, modulations, attention_mask;
    std::optional<DitSelfCacheInputs> self_cache;
    int64_t output_start = 0, output_tokens = 0;
    std::vector<core::TensorValue> frame_conditions, vector_conditions;
    // Optional prepared, head-major cross K/V. The graph must not traverse producers.
    std::vector<DitContextKV> context_kv;
};

// Builds the complete estimator. No graph ownership, execution or checkpoint parsing.
class DitModule {
public:
    explicit DitModule(DitConfig config);
    const DitConfig & config() const noexcept { return config_; }
    core::TensorValue build(core::ModuleBuildContext & ctx,
        const DitForwardInputs & inputs, const DitWeights & weights, ggml_cgraph * graph = nullptr) const;
    core::TensorValue build_modulations(core::ModuleBuildContext & ctx,
        const DitForwardInputs & inputs, const DitWeights & weights) const;
    std::vector<DitContextKV> build_context(core::ModuleBuildContext & ctx,
        const core::TensorValue & context, const DitWeights & weights) const;

private:
    DitConfig config_;
};

} // namespace engine::modules
