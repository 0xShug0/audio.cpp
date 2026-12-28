#include "engine/models/fish_audio/ar.h"

#include "discrete_sampling.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/packed_linear_weights.h"
#include "engine/framework/modules/transformers/causal_decoder.h"
#include "engine/framework/modules/transformers/decoder.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"
#include "engine/framework/sampling/torch_random.h"

#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
#include "hip_fast_sampler.h"
#endif
#ifdef ENGINE_HAS_METAL_FISH_FAST_SAMPLER
#include "metal_fast_sampler.h"
#endif

#include "engine/framework/core/constant_tensor_cache.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpp.h>
#include <ggml.h>
#ifdef ENGINE_HAS_METAL_FISH_FAST_SAMPLER
#include <ggml-metal.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace engine::models::fish_audio {
namespace {

namespace binding = engine::modules::binding;
using Clock = std::chrono::steady_clock;

constexpr int64_t kRasWindow = 10;
constexpr float kRasHighTemperature = 1.0F;
constexpr float kRasHighTopP = 0.9F;

struct FishARProfile {
    double graph_build_prefill_ms = 0.0;
    double graph_build_step_ms = 0.0;
    double graph_build_fast_ms = 0.0;
    double slow_embedding_ms = 0.0;
    double fast_embedding_ms = 0.0;
    double prefill_input_upload_ms = 0.0;
    double prefill_graph_ms = 0.0;
    double prefill_output_read_ms = 0.0;
    double step_input_upload_ms = 0.0;
    double step_mask_upload_ms = 0.0;
    double step_graph_ms = 0.0;
    double step_output_read_ms = 0.0;
    double fast_input_upload_ms = 0.0;
    double fast_mask_upload_ms = 0.0;
    double fast_graph_ms = 0.0;
    double fast_output_read_ms = 0.0;
    double sample_bias_ms = 0.0;
    double sample_main_ms = 0.0;
    double sample_high_ms = 0.0;
    double sample_fast_ms = 0.0;
    int64_t prefill_runs = 0;
    int64_t step_runs = 0;
    int64_t fast_runs = 0;
    int64_t generated_frames = 0;
};

#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
// The device-resident fast-AR path (embedding gather, mask and position kernel and an exact top-k on the device;
// the final draw stays on the host) runs on HIP and CUDA.
bool device_fast_path_backend(core::BackendType type) {
    return type == core::BackendType::Hip || type == core::BackendType::Cuda;
}
#endif

struct SampleCandidate {
    int32_t index = 0;
    float probability = 0.0F;
};

struct SampleDistribution {
    size_t source_size = 0;
    std::vector<SampleCandidate> candidates;
};

struct GgmlContextDeleter {
    void operator()(ggml_context * ctx) const noexcept {
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

struct FishLayerWeights {
    assets::TensorDataF32 input_norm;
    core::TensorValue qkv_proj;
    core::TensorValue o_proj;
    std::optional<assets::TensorDataF32> q_norm;
    std::optional<assets::TensorDataF32> k_norm;
    assets::TensorDataF32 post_norm;
    core::TensorValue gate_up_proj;
    core::TensorValue down_proj;
};

struct FishDualARWeights {
    std::shared_ptr<core::BackendWeightStore> store;
    assets::TensorData text_embedding_host;
    assets::TensorData codebook_embedding_host;
    assets::TensorData fast_embedding_host;
    core::TensorValue text_embedding;
    std::vector<FishLayerWeights> slow_layers;
    assets::TensorDataF32 slow_norm;
    std::vector<FishLayerWeights> fast_layers;
    assets::TensorDataF32 fast_norm;
    core::TensorValue fast_output;
};

struct SlowForwardOutput {
    std::vector<float> logits;
    std::vector<float> hidden;
};

struct SlowPrefillOutput {
    SlowForwardOutput forward;
};

struct FishPrefillCacheTarget {
    std::vector<core::TensorValue> keys;
    std::vector<core::TensorValue> values;
    // The lane of a batched cache ([batch, steps, heads, head_dim]) to fill; 0 for the single-sequence cache.
    int64_t lane = 0;
};

modules::DecoderActivationCastPolicy fish_activation_cast_policy(core::BackendType backend_type) {
    modules::DecoderActivationCastPolicy policy;
    if (backend_type == core::BackendType::Vulkan) {
        return policy;
    }
    policy.enabled = true;
    policy.type = GGML_TYPE_BF16;
    // One ROUND_BF16 kernel per cast point instead of two cast kernels (F32 -> BF16 -> F32), which ggml can also fuse
    // into the op before it; the values are the same. About 13 cast points a layer, so on CUDA this removes ~780 of
    // the slow step's ~2,700 kernels and 68 of each fast step's 225.
    policy.fused_round = backend_type == core::BackendType::Cuda || backend_type == core::BackendType::Hip ||
                         backend_type == core::BackendType::Metal;
    policy.after_input_norm = true;
    policy.after_qkv_projection = true;
    policy.after_qk_norm = true;
    policy.after_rope = true;
    // The slow and fast AR keep their static KV caches in BF16/F16, so rounding the updated cache to BF16 changes no
    // value. On CUDA, HIP, and Metal the cache feeds flash attention directly in F16; skipping the round trip drops a
    // BF16 copy and an F32 conversion of the whole cache per layer and decode step.
    const bool direct_f16_kv =
        core::uses_ggml_cuda_or_hip_backend(backend_type) || backend_type == core::BackendType::Metal;
    policy.after_static_cache_update = !direct_f16_kv;
    policy.after_attention = true;
    policy.after_attention_output = true;
    policy.after_residual = true;
    policy.after_ffn_norm = true;
    policy.after_mlp_projection = true;
    policy.after_mlp_silu = true;
    policy.after_mlp_mul = true;
    policy.after_output = true;
    return policy;
}

// Storage type of the static K/V caches. Vulkan keeps F32. On CUDA, HIP, and Metal, K (after RoPE) and V (after the
// QKV projection) feed flash attention directly in F16; storing the cache in F16 matches CUDA/HIP and avoids the
// per-step full-cache BF16->F32->F16 conversion. Other backends keep BF16.
ggml_type fish_kv_cache_type(core::BackendType backend_type) {
    if (backend_type == core::BackendType::Vulkan) {
        return GGML_TYPE_F32;
    }
    return (core::uses_ggml_cuda_or_hip_backend(backend_type) || backend_type == core::BackendType::Metal)
        ? GGML_TYPE_F16
        : GGML_TYPE_BF16;
}

modules::CausalDecoderConfig make_slow_decoder_config(
    const FishAudioTextConfig & config,
    core::BackendType backend_type) {
    modules::CausalDecoderConfig out;
    out.stack.hidden_size = config.dim;
    out.stack.num_attention_heads = config.n_head;
    out.stack.num_key_value_heads = config.n_local_heads;
    out.stack.head_dim = config.head_dim;
    out.stack.intermediate_size = config.intermediate_size;
    out.stack.layers = config.n_layer;
    out.stack.rms_norm_eps = config.norm_eps;
    out.stack.rope_theta = config.rope_base;
    out.stack.rope_type = GGML_ROPE_TYPE_NORMAL;
    out.stack.attention_precision = GGML_PREC_F32;
    out.stack.qkv_layout = modules::DecoderQKVLayout::PackedQKV;
    out.stack.use_qk_norm = config.attention_qk_norm;
    out.stack.activation_cast = fish_activation_cast_policy(backend_type);
    out.stack.runtime.attention.prefill_mode = modules::DecoderAttentionMode::FlashGroupedViewKV;
    out.stack.runtime.attention.static_mode = modules::DecoderAttentionMode::FlashGroupedViewKV;
    out.stack.runtime.static_cache.update_mode = modules::DecoderStaticCacheUpdateMode::DirectSetRows;
    out.stack.runtime.static_cache.set_rows_mode = modules::DecoderStaticCacheSetRowsMode::BackendViewOptimized;
    out.stack.runtime.mlp.mode = modules::DecoderMLPMode::PackedGateUp;
    out.logits_size = config.vocab_size;
    out.logits_mode = modules::CausalDecoderLogitsMode::LastStep;
    out.lm_head_precision = GGML_PREC_F32;
    return out;
}

modules::CausalDecoderConfig make_fast_decoder_config(
    const FishAudioFastConfig & config,
    core::BackendType backend_type) {
    modules::CausalDecoderConfig out;
    out.stack.hidden_size = config.dim;
    out.stack.num_attention_heads = config.n_head;
    out.stack.num_key_value_heads = config.n_local_heads;
    out.stack.head_dim = config.head_dim;
    out.stack.intermediate_size = config.intermediate_size;
    out.stack.layers = config.n_layer;
    out.stack.rms_norm_eps = config.norm_eps;
    out.stack.rope_theta = config.rope_base;
    out.stack.rope_type = GGML_ROPE_TYPE_NORMAL;
    out.stack.attention_precision = GGML_PREC_F32;
    out.stack.qkv_layout = modules::DecoderQKVLayout::PackedQKV;
    out.stack.use_qk_norm = config.attention_qk_norm;
    out.stack.activation_cast = fish_activation_cast_policy(backend_type);
    out.stack.runtime.attention.prefill_mode = modules::DecoderAttentionMode::FlashGroupedViewKV;
    out.stack.runtime.attention.static_mode = modules::DecoderAttentionMode::FlashGroupedViewKV;
    out.stack.runtime.static_cache.update_mode = modules::DecoderStaticCacheUpdateMode::DirectSetRows;
    out.stack.runtime.static_cache.set_rows_mode = modules::DecoderStaticCacheSetRowsMode::BackendViewOptimized;
    out.stack.runtime.mlp.mode = modules::DecoderMLPMode::PackedGateUp;
    out.logits_size = config.vocab_size;
    out.logits_mode = modules::CausalDecoderLogitsMode::LastStep;
    out.lm_head_precision = GGML_PREC_F32;
    return out;
}

modules::DecoderLayerWeights bind_layer(
    core::ConstantTensorCache & constants,
    const FishLayerWeights & weights,
    bool use_qk_norm) {
    modules::DecoderLayerWeights out;
    out.input_norm = binding::norm_data(constants, weights.input_norm);
    out.self_attention.qkv_weight = weights.qkv_proj;
    out.self_attention.out_weight = weights.o_proj;
    if (use_qk_norm) {
        if (!weights.q_norm.has_value() || !weights.k_norm.has_value()) {
            throw std::runtime_error("Fish Audio q/k norm weights are missing");
        }
        out.q_norm = binding::norm_data(constants, *weights.q_norm);
        out.k_norm = binding::norm_data(constants, *weights.k_norm);
    }
    out.post_norm = binding::norm_data(constants, weights.post_norm);
    out.mlp.gate_up_proj = binding::linear_data(constants, weights.gate_up_proj);
    out.mlp.down_proj = binding::linear_data(constants, weights.down_proj);
    return out;
}

modules::CausalDecoderWeights bind_slow_weights(
    core::ConstantTensorCache & constants,
    const FishDualARWeights & weights,
    const FishAudioTextConfig & config) {
    modules::CausalDecoderWeights out;
    out.stack.layers.reserve(weights.slow_layers.size());
    for (const auto & layer : weights.slow_layers) {
        out.stack.layers.push_back(bind_layer(constants, layer, config.attention_qk_norm));
    }
    out.final_norm = binding::norm_data(constants, weights.slow_norm);
    out.lm_head = binding::linear_data(constants, weights.text_embedding);
    return out;
}

modules::DecoderLayerWeights bind_fast_layer(
    core::ConstantTensorCache & constants,
    const FishLayerWeights & weights,
    const FishAudioFastConfig & config) {
    return bind_layer(constants, weights, config.attention_qk_norm);
}

void copy_tensor_row_to_f32(const assets::TensorData & table, int64_t row, int64_t width, float * out) {
    if (row < 0 || width <= 0 || table.shape.rank != 2 || table.shape.dims[1] != width ||
        row >= table.shape.dims[0]) {
        throw std::runtime_error("Fish Audio embedding row lookup shape mismatch");
    }
    const size_t row_bytes = ggml_row_size(table.type, width);
    const size_t offset = static_cast<size_t>(row) * row_bytes;
    if (offset + row_bytes > table.bytes.size()) {
        throw std::runtime_error("Fish Audio embedding row lookup exceeded tensor storage");
    }
    const auto * bytes = reinterpret_cast<const uint8_t *>(table.bytes.data()) + offset;
    if (table.type == GGML_TYPE_F32) {
        std::memcpy(out, bytes, static_cast<size_t>(width) * sizeof(float));
    } else if (table.type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(bytes), out, width);
    } else if (table.type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(bytes), out, width);
    } else {
        throw std::runtime_error("Fish Audio host embedding lookup requires f32/f16/bf16 native embeddings");
    }
}

std::vector<float> lookup_row(const assets::TensorData & table, int64_t row, int64_t width) {
    std::vector<float> out(static_cast<size_t>(width), 0.0F);
    copy_tensor_row_to_f32(table, row, width, out.data());
    return out;
}

void add_row(const assets::TensorData & table, int64_t row, int64_t width, std::vector<float> & out) {
    std::vector<float> tmp(static_cast<size_t>(width), 0.0F);
    copy_tensor_row_to_f32(table, row, width, tmp.data());
    for (int64_t i = 0; i < width; ++i) {
        out[static_cast<size_t>(i)] += tmp[static_cast<size_t>(i)];
    }
}

bool is_semantic_token(const FishAudioConfig & config, int32_t token) {
    return token >= config.semantic_start_token_id && token <= config.semantic_end_token_id;
}

std::vector<float> build_slow_embeddings(
    const FishAudioConfig & config,
    const FishDualARWeights & weights,
    const int32_t * matrix,
    int64_t steps) {
    const int64_t rows = config.fast.num_codebooks + 1;
    const int64_t hidden = config.text.dim;
    std::vector<float> out(static_cast<size_t>(steps * hidden), 0.0F);
    const float semantic_scale = 1.0F / std::sqrt(static_cast<float>(rows));
    for (int64_t step = 0; step < steps; ++step) {
        const int32_t token = matrix[step];
        auto row = lookup_row(weights.text_embedding_host, token, hidden);
        if (is_semantic_token(config, token)) {
            for (int64_t codebook = 0; codebook < config.fast.num_codebooks; ++codebook) {
                const int32_t code = matrix[(codebook + 1) * steps + step];
                add_row(
                    weights.codebook_embedding_host,
                    codebook * config.fast.vocab_size + code,
                    hidden,
                    row);
            }
            for (float & value : row) {
                value *= semantic_scale;
            }
        }
        std::copy(row.begin(), row.end(), out.begin() + static_cast<std::ptrdiff_t>(step * hidden));
    }
    return out;
}

std::vector<float> build_slow_embedding_for_frame(
    const FishAudioConfig & config,
    const FishDualARWeights & weights,
    const std::vector<int32_t> & frame) {
    if (static_cast<int64_t>(frame.size()) != config.fast.num_codebooks + 1) {
        throw std::runtime_error("Fish Audio frame size mismatch");
    }
    return build_slow_embeddings(config, weights, frame.data(), 1);
}

std::vector<float> build_fast_embedding(
    const FishAudioConfig & config,
    const FishDualARWeights & weights,
    int32_t code) {
    return lookup_row(weights.fast_embedding_host, code, config.fast.dim);
}

#if defined(ENGINE_HAS_METAL_FISH_FAST_SAMPLER)
struct MetalTensorBufferView {
    void * buffer = nullptr;
    size_t offset = 0;
};

MetalTensorBufferView metal_tensor_buffer_view(const ggml_tensor * tensor) {
    MetalTensorBufferView view;
    if (tensor == nullptr ||
        !ggml_backend_metal_get_tensor_buffer(tensor, &view.buffer, &view.offset)) {
        view.buffer = nullptr;
        view.offset = 0;
    }
    return view;
}

struct MetalFastSamplerDeleter {
    void operator()(void * workspace) const noexcept { detail::metal_fast_sampler_destroy(workspace); }
};
#endif

FishLayerWeights load_layer(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const std::string & prefix,
    int64_t hidden,
    int64_t heads,
    int64_t kv_heads,
    int64_t head_dim,
    int64_t intermediate,
    bool qk_norm,
    assets::TensorStorageType storage_type) {
    FishLayerWeights w;
    w.input_norm = source.require_f32_tensor(prefix + ".attention_norm.weight", {hidden});
    // QKV and gate/up are packed along the leading dimension by the shared builder, which records views of one
    // device tensor and copies each source from the mapped file at upload time: no host-side concatenation.
    modules::PackedLinearWeightsConfig qkv_config;
    qkv_config.in_features = hidden;
    qkv_config.defer_upload = true;
    qkv_config.sources = {
        {prefix + ".attention.q_proj.weight", std::nullopt, heads * head_dim},
        {prefix + ".attention.k_proj.weight", std::nullopt, kv_heads * head_dim},
        {prefix + ".attention.v_proj.weight", std::nullopt, kv_heads * head_dim},
    };
    w.qkv_proj = modules::PackedLinearWeightsBuilder(std::move(qkv_config)).build(store, source, storage_type).weight;
    w.o_proj = store.load_tensor(source, prefix + ".attention.wo.weight", storage_type, {hidden, heads * head_dim});
    if (qk_norm) {
        w.q_norm = source.require_f32_tensor(prefix + ".attention.q_norm.weight", {head_dim});
        w.k_norm = source.require_f32_tensor(prefix + ".attention.k_norm.weight", {head_dim});
    }
    w.post_norm = source.require_f32_tensor(prefix + ".ffn_norm.weight", {hidden});
    w.down_proj = store.load_tensor(source, prefix + ".feed_forward.w2.weight", storage_type, {hidden, intermediate});
    modules::PackedLinearWeightsConfig gate_up_config;
    gate_up_config.in_features = hidden;
    gate_up_config.defer_upload = true;
    gate_up_config.sources = {
        {prefix + ".feed_forward.w1.weight", std::nullopt, intermediate},
        {prefix + ".feed_forward.w3.weight", std::nullopt, intermediate},
    };
    w.gate_up_proj =
        modules::PackedLinearWeightsBuilder(std::move(gate_up_config)).build(store, source, storage_type).weight;
    return w;
}

FishDualARWeights load_ar_weights(
    const FishAudioAssets & assets,
    ggml_backend_t backend,
    core::BackendType backend_type,
    size_t weight_context_bytes,
    assets::TensorStorageType storage_type) {
    const auto & source = *assets.model_weights;
    const auto & config = assets.config;
    FishDualARWeights weights;
    weights.store = std::make_shared<core::BackendWeightStore>(
        backend,
        backend_type,
        "fish_audio.ar.weights",
        weight_context_bytes);
    weights.text_embedding_host = source.require_tensor(
        "embeddings.weight",
        assets::TensorStorageType::Native,
        {config.text.vocab_size, config.text.dim});
    weights.codebook_embedding_host = source.require_tensor(
        "codebook_embeddings.weight",
        assets::TensorStorageType::Native,
        {config.fast.vocab_size * config.fast.num_codebooks, config.text.dim});
    weights.fast_embedding_host = source.require_tensor(
        "fast_embeddings.weight",
        assets::TensorStorageType::Native,
        {config.fast.vocab_size, config.fast.dim});
    weights.text_embedding = weights.store->load_tensor(
        source,
        "embeddings.weight",
        storage_type,
        {config.text.vocab_size, config.text.dim});
    weights.slow_layers.reserve(static_cast<size_t>(config.text.n_layer));
    for (int64_t i = 0; i < config.text.n_layer; ++i) {
        weights.slow_layers.push_back(load_layer(
            *weights.store,
            source,
            "layers." + std::to_string(i),
            config.text.dim,
            config.text.n_head,
            config.text.n_local_heads,
            config.text.head_dim,
            config.text.intermediate_size,
            config.text.attention_qk_norm,
            storage_type));
    }
    weights.slow_norm = source.require_f32_tensor("norm.weight", {config.text.dim});
    weights.fast_layers.reserve(static_cast<size_t>(config.fast.n_layer));
    for (int64_t i = 0; i < config.fast.n_layer; ++i) {
        weights.fast_layers.push_back(load_layer(
            *weights.store,
            source,
            "fast_layers." + std::to_string(i),
            config.fast.dim,
            config.fast.n_head,
            config.fast.n_local_heads,
            config.fast.head_dim,
            config.fast.intermediate_size,
            config.fast.attention_qk_norm,
            storage_type));
    }
    weights.fast_norm = source.require_f32_tensor("fast_norm.weight", {config.fast.dim});
    weights.fast_output = weights.store->load_tensor(
        source,
        "fast_output.weight",
        storage_type,
        {config.fast.vocab_size, config.fast.dim});
    weights.store->upload();
    return weights;
}

struct SampleState {
    uint64_t seed = 0;
    uint64_t call_index = 0;
    std::mt19937 rng;
    std::vector<int32_t> previous_main;
};

SampleDistribution logits_to_distribution(
    const std::vector<float> & logits,
    float temperature,
    float top_p,
    int top_k,
    bool metal_deterministic_ties = false) {
    if (logits.empty()) {
        throw std::runtime_error("Fish Audio sampling requires non-empty logits");
    }
    std::vector<int32_t> order;
    order.reserve(logits.size());
    float max_logit = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < logits.size(); ++i) {
        const float logit = logits[i];
        if (!std::isfinite(logit)) {
            continue;
        }
        order.push_back(static_cast<int32_t>(i));
        max_logit = std::max(max_logit, logit);
    }
    double denom = 0.0;
    for (const int32_t index : order) {
        denom += std::exp(logits[static_cast<size_t>(index)] - max_logit);
    }
    if (denom <= 0.0) {
        throw std::runtime_error("Fish Audio sampling logits produced zero probability mass");
    }
    const size_t candidate_count = std::min(order.size(), static_cast<size_t>(std::max(top_k, 1)));
    // Metal breaks equal-logit ties by lowest index so selection does not
    // depend on STL sorting order; other backends keep the legacy comparator.
    const auto by_logit_desc = [&](int32_t lhs, int32_t rhs) {
        const float a = logits[static_cast<size_t>(lhs)];
        const float b = logits[static_cast<size_t>(rhs)];
        return a > b || (metal_deterministic_ties && a == b && lhs < rhs);
    };
    if (candidate_count < order.size()) {
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(candidate_count), order.end(), by_logit_desc);
        order.resize(candidate_count);
    } else {
        std::sort(order.begin(), order.end(), by_logit_desc);
    }
    double cumulative = 0.0;
    std::vector<SampleCandidate> kept;
    kept.reserve(candidate_count);
    for (size_t i = 0; i < order.size(); ++i) {
        const int32_t index = order[i];
        const float logit = logits[static_cast<size_t>(index)];
        const float prob = static_cast<float>(std::exp(logit - max_logit) / denom);
        cumulative += prob;
        const bool remove = cumulative > static_cast<double>(top_p) && i != 0;
        if (!remove) {
            kept.push_back({index, 0.0F});
        }
    }
    float filtered_max = -std::numeric_limits<float>::infinity();
    const float temperature_scale = std::max(temperature, 1.0e-5F);
    for (const auto & candidate : kept) {
        filtered_max = std::max(filtered_max, logits[static_cast<size_t>(candidate.index)] / temperature_scale);
    }
    double filtered_denom = 0.0;
    for (auto & candidate : kept) {
        candidate.probability =
            std::exp(logits[static_cast<size_t>(candidate.index)] / temperature_scale - filtered_max);
        filtered_denom += candidate.probability;
    }
    if (filtered_denom <= 0.0) {
        throw std::runtime_error("Fish Audio sampling filter produced zero probability mass");
    }
    for (auto & candidate : kept) {
        candidate.probability = static_cast<float>(static_cast<double>(candidate.probability) / filtered_denom);
    }
    return {logits.size(), std::move(kept)};
}

int32_t sample_from_distribution(
    const SampleDistribution & distribution,
    SampleState & state,
    const sampling::TorchCudaSamplingPolicy & policy,
    bool metal_deterministic_sampling = false) {
    const uint64_t call_index = state.call_index++;
    if (!policy.cuda_fast_path) {
        if (metal_deterministic_sampling) {
            const size_t picked = sampling::sample_discrete_mt19937(
                distribution.candidates.begin(),
                distribution.candidates.end(),
                state.rng,
                [](const SampleCandidate & candidate) noexcept { return candidate.probability; });
            return distribution.candidates[picked].index;
        }
        std::vector<double> weights;
        weights.reserve(distribution.candidates.size());
        for (const auto & candidate : distribution.candidates) {
            weights.push_back(static_cast<double>(std::max(candidate.probability, 0.0F)));
        }
        std::discrete_distribution<size_t> sampler(weights.begin(), weights.end());
        return distribution.candidates[sampler(state.rng)].index;
    }
    int32_t best = 0;
    double best_score = -std::numeric_limits<double>::infinity();
    for (const auto & candidate : distribution.candidates) {
        if (!(candidate.probability > 0.0F)) {
            continue;
        }
        const float exponential = sampling::torch_cuda_tensor_iterator_exponential_element(
            state.seed,
            static_cast<uint64_t>(distribution.source_size),
            static_cast<uint64_t>(candidate.index),
            call_index,
            policy.multiprocessor_count,
            policy.max_threads_per_multiprocessor);
        const float uniform = std::exp(-exponential);
        const float uniform_bf16 = ggml_bf16_to_fp32(ggml_fp32_to_bf16(uniform));
        const float exponential_bf16 = ggml_bf16_to_fp32(ggml_fp32_to_bf16(-std::log(uniform_bf16)));
        const double score = static_cast<double>(candidate.probability) / static_cast<double>(exponential_bf16);
        if (score > best_score) {
            best_score = score;
            best = candidate.index;
        }
    }
    return best;
}

int32_t sample_from_logits(
    const std::vector<float> & logits,
    float temperature,
    float top_p,
    int top_k,
    SampleState & state,
    const sampling::TorchCudaSamplingPolicy & policy,
    bool metal_deterministic_sampling = false) {
    const auto distribution = logits_to_distribution(
        logits, temperature, top_p, top_k, metal_deterministic_sampling);
    return sample_from_distribution(
        distribution, state, policy, metal_deterministic_sampling);
}

#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
int32_t sample_from_hip_topk(
    const detail::HipFastTopKResult & result,
    size_t source_size,
    float temperature,
    float top_p,
    SampleState & state,
    const sampling::TorchCudaSamplingPolicy & policy) {
    if (result.count <= 0 || !(result.denom > 0.0)) {
        throw std::runtime_error("HIP Fish fast sampler produced an invalid distribution");
    }

    double cumulative = 0.0;
    int32_t kept_count = 0;
    for (int32_t i = 0; i < result.count; ++i) {
        const float probability = static_cast<float>(std::exp(result.logits[i] - result.max_logit) / result.denom);
        cumulative += probability;
        if (cumulative > static_cast<double>(top_p) && i != 0) {
            break;
        }
        ++kept_count;
    }

    const float temperature_scale = std::max(temperature, 1.0e-5F);
    float filtered_max = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < kept_count; ++i) {
        filtered_max = std::max(filtered_max, result.logits[i] / temperature_scale);
    }
    std::vector<SampleCandidate> candidates;
    candidates.reserve(static_cast<size_t>(kept_count));
    double filtered_denom = 0.0;
    for (int32_t i = 0; i < kept_count; ++i) {
        const float weight = std::exp(result.logits[i] / temperature_scale - filtered_max);
        candidates.push_back({result.indices[i], weight});
        filtered_denom += weight;
    }
    if (!(filtered_denom > 0.0)) {
        throw std::runtime_error("HIP Fish fast sampler produced zero filtered probability mass");
    }
    for (auto & candidate : candidates) {
        candidate.probability = static_cast<float>(static_cast<double>(candidate.probability) / filtered_denom);
    }

    const SampleDistribution distribution{source_size, std::move(candidates)};
    return sample_from_distribution(distribution, state, policy);
}
#endif

std::vector<float> apply_semantic_bias(
    const FishAudioConfig & config,
    int32_t im_end_id,
    const std::vector<float> & logits) {
    std::vector<float> out(logits.size(), -std::numeric_limits<float>::infinity());
    const int64_t begin = std::max<int64_t>(0, config.semantic_start_token_id);
    const int64_t end = std::min<int64_t>(static_cast<int64_t>(logits.size()) - 1, config.semantic_end_token_id);
    for (int64_t i = begin; i <= end; ++i) {
        out[static_cast<size_t>(i)] = logits[static_cast<size_t>(i)];
    }
    if (im_end_id >= 0 && static_cast<size_t>(im_end_id) < logits.size()) {
        out[static_cast<size_t>(im_end_id)] = logits[static_cast<size_t>(im_end_id)];
    }
    return out;
}

core::TensorValue make_fish_causal_mask(
    core::ModuleBuildContext &,
    core::ConstantTensorCache & constants,
    int64_t steps) {
    auto values = modules::causal_prefill_mask_values(1, steps);
    return constants.make_tensor(
        core::TensorShape::from_dims({1, 1, steps, steps}),
        GGML_TYPE_F16,
        values.data(),
        values.size() * sizeof(ggml_fp16_t));
}

struct FishCausalDecoderOutputs {
    core::TensorValue hidden;
    core::TensorValue logits;
    modules::DecoderStackState state;
};

FishCausalDecoderOutputs build_fish_causal_decoder(
    core::ModuleBuildContext & ctx,
    core::ConstantTensorCache & constants,
    const core::TensorValue & input,
    const core::TensorValue & positions,
    const modules::CausalDecoderWeights & weights,
    const modules::CausalDecoderConfig & config,
    bool norm_fastlayer_input) {
    auto mask = make_fish_causal_mask(ctx, constants, input.shape.dims[1]);
    auto x = input;
    modules::DecoderStackState state;
    state.layers.reserve(weights.stack.layers.size());
    const auto layer_config = modules::decoder_layer_config_from_stack(config.stack);
    const modules::DecoderLayerModule layer_module(layer_config);
    for (const auto & layer : weights.stack.layers) {
        auto out = layer_module.build(ctx, x, positions, layer, std::nullopt, std::nullopt, mask);
        x = out.output;
        auto state_key = core::wrap_tensor(ggml_dup(ctx.ggml, out.key.tensor), out.key.shape, out.key.type);
        auto state_value = core::wrap_tensor(ggml_dup(ctx.ggml, out.value.tensor), out.value.shape, out.value.type);
        state.layers.push_back({state_key, state_value});
    }
    auto hidden_sequence = modules::RMSNormModule({config.stack.hidden_size, config.stack.rms_norm_eps, true, false})
                               .build(ctx, x, weights.final_norm);
    const int64_t steps = hidden_sequence.shape.dims[1];
    auto fast_hidden_source = norm_fastlayer_input ? hidden_sequence : x;
    auto hidden = modules::SliceModule({1, steps - 1, 1}).build(ctx, fast_hidden_source);
    auto logits = modules::LinearModule({config.stack.hidden_size, config.logits_size, false, config.lm_head_precision})
                      .build(ctx, modules::SliceModule({1, steps - 1, 1}).build(ctx, hidden_sequence), weights.lm_head);
    auto hidden_out = core::wrap_tensor(ggml_dup(ctx.ggml, hidden.tensor), hidden.shape, hidden.type);
    auto logits_out = core::wrap_tensor(ggml_dup(ctx.ggml, logits.tensor), logits.shape, logits.type);
    return {hidden_out, logits_out, std::move(state)};
}

// The lm_head rows the slow-step sampler can pick (the semantic range and im_end), as {begin, rows}; the whole
// vocabulary when that range is not a small part of it.
std::pair<int64_t, int64_t> semantic_lm_rows(const FishAudioConfig & full) {
    const int64_t vocab = full.text.vocab_size;
    const int64_t begin = std::min(full.semantic_start_token_id, full.im_end_token_id);
    const int64_t end = std::max(full.semantic_end_token_id, full.im_end_token_id);
    // Only worth it when the range is a small part of the vocabulary.
    if (begin >= 0 && end < vocab && (end - begin + 1) * 4 < vocab) {
        return {begin, end - begin + 1};
    }
    return {0, vocab};
}

// lm_rows > 0: project onto rows [lm_row_begin, lm_row_begin + lm_rows) of the lm_head only. Each
// output row of a matrix-vector product is computed on its own, so the logits in that range are the
// same values the full projection gives; the slow step's sampler never looks outside it.
core::TensorValue build_fish_lm_head(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & hidden,
    const modules::CausalDecoderWeights & weights,
    const modules::CausalDecoderConfig & config,
    int64_t lm_row_begin,
    int64_t lm_rows) {
    auto lm_head = weights.lm_head;
    int64_t out_rows = config.logits_size;
    if (lm_rows > 0 && lm_rows < config.logits_size && !config.use_lm_head_bias) {
        ggml_tensor * w = weights.lm_head.weight.tensor;
        ggml_tensor * rows = ggml_view_2d(ctx.ggml, w, w->ne[0], lm_rows, w->nb[1],
                                          static_cast<size_t>(lm_row_begin) * w->nb[1]);
        lm_head.weight = core::wrap_tensor(
            rows, core::TensorShape::from_dims({lm_rows, config.stack.hidden_size}), weights.lm_head.weight.type);
        out_rows = lm_rows;
    }
    return modules::LinearModule({
                                     config.stack.hidden_size,
                                     out_rows,
                                     config.use_lm_head_bias,
                                     config.lm_head_precision,
                                 })
        .build(ctx, hidden, lm_head);
}

struct FishStaticDecoderOutputs {
    core::TensorValue hidden;
    core::TensorValue logits;
    runtime::TransformerKVCache cache;
};

enum class FishStaticDecoderOutputMode {
    Normal,
    // Two-row block graph for fast-AR positions 0+1: writes both cache slots and
    // returns the final-row logits (final norm + lm_head on the last row only).
    BlockLastRow,
    // Returns only the static KV cache: skips the last layer tail, final norm,
    // and lm_head for the fast AR init step.
    CacheOnly,
};

FishStaticDecoderOutputs build_fish_static_decoder(
    core::ModuleBuildContext & ctx,
    ggml_cgraph * graph,
    const core::TensorValue & input,
    const core::TensorValue & positions,
    const modules::CausalDecoderWeights & weights,
    const modules::CausalDecoderConfig & config,
    int64_t cache_steps,
    const core::TensorValue & attention_mask,
    const core::TensorValue & cache_slot,
    std::vector<core::TensorValue> cache_keys,
    std::vector<core::TensorValue> cache_values,
    bool norm_fastlayer_input,
    int64_t lm_row_begin = 0,
    int64_t lm_rows = -1,
    FishStaticDecoderOutputMode output_mode = FishStaticDecoderOutputMode::Normal) {
    const bool block_cache = output_mode == FishStaticDecoderOutputMode::BlockLastRow;
    if (cache_keys.size() != weights.stack.layers.size() || cache_values.size() != weights.stack.layers.size()) {
        throw std::runtime_error("Fish Audio static decoder cache layer count mismatch");
    }
    const int64_t step_elems = config.stack.num_key_value_heads * config.stack.head_dim;
    auto x = input;
    const auto layer_config = modules::decoder_layer_config_from_stack(config.stack);
    const modules::DecoderLayerModule layer_module(layer_config);
    for (size_t layer_index = 0; layer_index < weights.stack.layers.size(); ++layer_index) {
        if (output_mode == FishStaticDecoderOutputMode::CacheOnly &&
            layer_index + 1 == weights.stack.layers.size()) {
            layer_module.build_with_static_cache_write_only(
                ctx,
                graph,
                x,
                positions,
                weights.stack.layers[layer_index],
                cache_keys[layer_index],
                cache_values[layer_index],
                cache_slot);
            break;
        }
        auto out = block_cache
            ? layer_module.build_with_static_cache_block(
                  ctx,
                  graph,
                  x,
                  positions,
                  weights.stack.layers[layer_index],
                  cache_keys[layer_index],
                  cache_values[layer_index],
                  cache_slot,
                  attention_mask)
            : layer_module.build_with_static_cache_tail(
                  ctx,
                  graph,
                  x,
                  positions,
                  weights.stack.layers[layer_index],
                  cache_keys[layer_index],
                  cache_values[layer_index],
                  cache_slot,
                  attention_mask);
        x = out.output;
    }
    core::TensorValue hidden;
    core::TensorValue logits;
    core::TensorValue fast_hidden;
    if (output_mode == FishStaticDecoderOutputMode::Normal || block_cache) {
        auto head_input = block_cache
            ? modules::SliceModule({1, x.shape.dims[1] - 1, 1}).build(ctx, x)
            : x;
        hidden = modules::RMSNormModule({config.stack.hidden_size, config.stack.rms_norm_eps, true, false})
                     .build(ctx, head_input, weights.final_norm);
        logits = build_fish_lm_head(ctx, hidden, weights, config, lm_row_begin, lm_rows);
        fast_hidden = norm_fastlayer_input ? hidden : x;
    }
    runtime::TransformerKVCacheOptions cache_options;
    cache_options.lazy_import_scratch = true;
    cache_options.allow_bf16_storage = !cache_keys.empty() && cache_keys.front().type == GGML_TYPE_BF16;
    cache_options.allow_f16_storage = !cache_keys.empty() && cache_keys.front().type == GGML_TYPE_F16;
    return {
        fast_hidden,
        logits,
        runtime::TransformerKVCache(
            cache_steps,
            step_elems,
            std::move(cache_keys),
            std::move(cache_values),
            cache_options),
    };
}

struct FishBatchedDecoderOutputs {
    core::TensorValue hidden;
    core::TensorValue logits;
};

// The static decoder over [batch, 1, hidden] inputs, one KV lane per sequence ([batch, steps, heads, head_dim]
// caches): the framework's batched decoder stack (DecoderHiddenModule::build_static_cache_tail_batched, per-lane
// positions or one shared position, flattened per-lane cache slots and a [batch, 1, 1, steps] mask), then the same
// lm_head projection as the single-sequence graph.
FishBatchedDecoderOutputs build_fish_static_decoder_batched(
    core::ModuleBuildContext & ctx,
    ggml_cgraph * graph,
    const core::TensorValue & input,
    const core::TensorValue & positions,
    const modules::CausalDecoderWeights & weights,
    const modules::CausalDecoderConfig & config,
    const core::TensorValue & attention_mask,
    const core::TensorValue & cache_slot,
    const runtime::TransformerBatchedKVCache & cache,
    bool norm_fastlayer_input,
    int64_t lm_row_begin = 0,
    int64_t lm_rows = -1) {
    modules::DecoderHiddenConfig hidden_config;
    hidden_config.stack = config.stack;
    hidden_config.static_cache_type = cache.key_tensor(0).type;
    modules::DecoderHiddenWeights hidden_weights{weights.stack, weights.final_norm};
    runtime::TransformerKVCacheOptions cache_options;
    cache_options.lazy_import_scratch = true;  // the returned cache object is not used: no host scratch
    auto out = modules::DecoderHiddenModule(hidden_config).build_static_cache_tail_batched(
        ctx, graph, input, positions, hidden_weights, cache.cache_steps(), attention_mask, cache_slot, &cache,
        cache_options);
    auto logits = build_fish_lm_head(ctx, out.hidden, weights, config, lm_row_begin, lm_rows);
    return {norm_fastlayer_input ? out.hidden : out.sequence, logits};
}

}  // namespace

class FishDualARWeightsRuntime {
public:
    FishDualARWeightsRuntime(
        std::shared_ptr<const FishAudioAssets> assets,
        core::BackendConfig backend_config,
        int threads,
        size_t graph_arena_bytes,
        size_t weight_context_bytes,
        assets::TensorStorageType weight_storage_type)
        : assets_(std::move(assets)),
          threads_(threads),
          graph_arena_bytes_(graph_arena_bytes) {
        if (assets_ == nullptr) {
            throw std::runtime_error("Fish Audio AR weights runtime requires assets");
        }
        backend_config.threads = threads_;
        backend_ = core::init_backend(backend_config);
        backend_type_ = core::backend_type(backend_);
        weights_ = std::make_shared<FishDualARWeights>(
            load_ar_weights(*assets_, backend_, backend_type_, weight_context_bytes, weight_storage_type));
        slow_step_constants_ = std::make_unique<core::ConstantTensorCache>(
            backend_,
            threads_,
            "fish_audio.ar.step.constants",
            256ull * 1024ull * 1024ull);
        fast_constants_ = std::make_unique<core::ConstantTensorCache>(
            backend_,
            threads_,
            "fish_audio.ar.fast.constants",
            256ull * 1024ull * 1024ull);
    }

    ~FishDualARWeightsRuntime() {
        fast_constants_.reset();
        slow_step_constants_.reset();
        weights_.reset();
        core::free_backend(backend_);
    }

    FishDualARWeightsRuntime(const FishDualARWeightsRuntime &) = delete;
    FishDualARWeightsRuntime & operator=(const FishDualARWeightsRuntime &) = delete;

    const FishAudioAssets & assets() const noexcept {
        return *assets_;
    }

    const FishDualARWeights & weights() const noexcept {
        return *weights_;
    }

    int threads() const noexcept {
        return threads_;
    }

    size_t graph_arena_bytes() const noexcept {
        return graph_arena_bytes_;
    }

    ggml_backend_t backend() const noexcept {
        return backend_;
    }

    core::BackendType backend_type() const noexcept {
        return backend_type_;
    }

    core::ConstantTensorCache & slow_step_constants() const noexcept {
        return *slow_step_constants_;
    }

    core::ConstantTensorCache & fast_constants() const noexcept {
        return *fast_constants_;
    }

private:
    std::shared_ptr<const FishAudioAssets> assets_;
    std::shared_ptr<const FishDualARWeights> weights_;
    int threads_ = 1;
    size_t graph_arena_bytes_ = 0;
    ggml_backend_t backend_ = nullptr;
    core::BackendType backend_type_ = core::BackendType::Cpu;
    std::unique_ptr<core::ConstantTensorCache> slow_step_constants_;
    std::unique_ptr<core::ConstantTensorCache> fast_constants_;
};

class FishAudioDualARRuntime::Impl {
public:
    Impl(
        std::shared_ptr<const FishAudioAssets> assets,
        core::BackendConfig backend_config,
        int threads,
        size_t graph_arena_bytes,
        size_t weight_context_bytes,
        assets::TensorStorageType weight_storage_type)
        : runtime_(std::make_shared<FishDualARWeightsRuntime>(
              std::move(assets),
              backend_config,
              threads,
              graph_arena_bytes,
              weight_context_bytes,
              weight_storage_type)),
          sampling_policy_(sampling::resolve_torch_cuda_sampling_policy(
              runtime_->backend_type(),
              backend_config.device,
              "fish_audio.ar.cuda_sampling_policy",
              "Fish Audio",
              sampling::TorchCudaSamplingPolicyFailureMode::FallbackToDefault)) {}

    ~Impl() {
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
        batch_step_graph_.reset();
        batch_fast_graph_.reset();
#endif
        prefill_graph_.reset();
        step_graph_.reset();
        fast_graph_.reset();
        runtime_.reset();
    }

    engine::codecs::FishDacCodes generate(
        const FishAudioPrompt & prompt,
        const FishAudioGenerationOptions & options,
        const std::function<void(const std::vector<int32_t> &)> & on_frame) {
        FishARProfile profile;
        const auto & assets = runtime_->assets();
        const auto & weights = runtime_->weights();
        if (prompt.codebook_rows != assets.config.fast.num_codebooks + 1 ||
            static_cast<int64_t>(prompt.matrix.size()) != prompt.codebook_rows * prompt.steps) {
            throw std::runtime_error("Fish Audio AR prompt shape mismatch");
        }
        const int64_t max_new_tokens = std::min(options.max_new_tokens, assets.config.text.max_seq_len - prompt.steps);
        if (max_new_tokens <= 0) {
            throw std::runtime_error("Fish Audio prompt leaves no room for generated tokens");
        }
        // Prefill writes into the reusable step KV cache; rebuild the copy graph for each request.
        prefill_graph_.reset();
        ensure_fast_graph(profile);
        ensure_step_graph(prompt.steps + max_new_tokens, profile, semantic_head_enabled());
        ensure_prefill_graph(prompt.steps, profile);
        SampleState sample;
        sample.seed = options.seed;
        sample.rng.seed(options.seed);
        sample.previous_main.assign(static_cast<size_t>(kRasWindow), 0);
        auto timing_start = Clock::now();
        auto embeddings = build_slow_embeddings(assets.config, weights, prompt.matrix.data(), prompt.steps);
        profile.slow_embedding_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
        auto prefill = prefill_graph_->run(embeddings, profile);
        std::vector<int32_t> generated_frame_major;
        generated_frame_major.reserve(static_cast<size_t>(max_new_tokens * assets.config.fast.num_codebooks));
        auto frame = sample_frame(prefill.forward.logits, prefill.forward.hidden, options, sample, false, profile);
        if (frame.front() == im_end_id()) {
            log_profile(profile);
            return engine::codecs::FishDacCodes{{}, assets.config.fast.num_codebooks, 0};
        }
        append_frame(generated_frame_major, frame);
        ++profile.generated_frames;
        step_graph_->finish_prefill(prompt.steps);
        bool ended_by_im_end = false;
        for (int64_t step = 1; step < max_new_tokens; ++step) {
            timing_start = Clock::now();
            const auto input = build_slow_embedding_for_frame(assets.config, weights, frame);
            profile.slow_embedding_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
            auto step_out = step_graph_->run(
                input,
                profile,
                runtime_->backend_type() == core::BackendType::Metal
                    ? semantic_head_enabled()
                    : fast_graph_->has_device_sampler());
#else
            auto step_out = step_graph_->run(input, profile, semantic_head_enabled());
#endif
            // The last frame is discarded on a length-limited generation.
            // Only publish it once a subsequent decoding step has started.
            if (on_frame) on_frame(std::vector<int32_t>(frame.begin() + 1, frame.end()));
            frame = sample_frame(step_out.logits, step_out.hidden, options, sample, true, profile);
            if (frame.front() == im_end_id()) {
                ended_by_im_end = true;
                break;
            }
            append_frame(generated_frame_major, frame);
            ++profile.generated_frames;
        }
        if (!ended_by_im_end && !generated_frame_major.empty()) {
            generated_frame_major.resize(generated_frame_major.size() - static_cast<size_t>(assets.config.fast.num_codebooks));
            --profile.generated_frames;
        }
        auto out = codes_from_frames(generated_frame_major);
        log_profile(profile);
        return out;
    }

    bool supports_batch(const FishAudioGenerationOptions & options) const {
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
        return device_fast_path_backend(runtime_->backend_type()) &&
            options.top_k > 0 && options.top_k <= detail::kHipFastSamplerMaxTopK;
#else
        (void) options;
        return false;
#endif
    }

    // Native batching: 2 to kMaxBatch prompts in one batched slow step and one batched fast AR per frame, padded to
    // batch 2 or 4 (CUDA graphs are captured per shape). Each lane is prefilled on its own, has its own SampleState
    // (seed, draw count, RAS window) and retires on im_end or at its max_new_tokens, when on_done gets its codes; the
    // batch runs until every lane has retired. The codes follow the same rules as generate() per lane, but are not
    // token-identical to it: the batched slow step rounds attention differently.
    std::vector<engine::codecs::FishDacCodes> generate_batch(
        const std::vector<FishAudioPrompt> & prompts,
        const std::vector<FishAudioGenerationOptions> & options,
        const std::function<void(size_t, const engine::codecs::FishDacCodes &)> & on_done) {
#ifndef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
        (void) prompts;
        (void) options;
        (void) on_done;
        throw std::runtime_error("Fish Audio native batching needs the CUDA or HIP fast-AR sampler");
#else
        const auto & assets = runtime_->assets();
        const auto & config = assets.config;
        const auto & weights = runtime_->weights();
        const size_t lanes = prompts.size();
        if (lanes < 2 || lanes > static_cast<size_t>(FishAudioDualARRuntime::kMaxBatch) || options.size() != lanes) {
            throw std::runtime_error("Fish Audio batched generation takes 2 to 4 prompts, one options entry each");
        }
        FishARProfile profile;
        const int64_t batch = lanes <= 2 ? 2 : FishAudioDualARRuntime::kMaxBatch;
        std::vector<int64_t> max_new_tokens(lanes, 0);
        int64_t capacity = 0;
        for (size_t lane = 0; lane < lanes; ++lane) {
            const auto & prompt = prompts[lane];
            if (!supports_batch(options[lane])) {
                throw std::runtime_error("Fish Audio batched generation needs the device fast-AR sampler and top_k <= 256");
            }
            if (prompt.codebook_rows != config.fast.num_codebooks + 1 ||
                static_cast<int64_t>(prompt.matrix.size()) != prompt.codebook_rows * prompt.steps) {
                throw std::runtime_error("Fish Audio AR prompt shape mismatch");
            }
            max_new_tokens[lane] = std::min(options[lane].max_new_tokens, config.text.max_seq_len - prompt.steps);
            if (max_new_tokens[lane] <= 0) {
                throw std::runtime_error("Fish Audio prompt leaves no room for generated tokens");
            }
            capacity = std::max(capacity, prompt.steps + max_new_tokens[lane]);
        }
        ensure_batch_graphs(batch, capacity, profile);
        auto & step = *batch_step_graph_;
        step.reset();

        // Each lane's prompt goes into its own cache lane through the single-sequence prefill graph.
        std::vector<int64_t> prefilled(static_cast<size_t>(batch), 0);
        std::vector<std::vector<float>> slow_logits(lanes);
        std::vector<float> slow_hidden(static_cast<size_t>(batch * config.text.dim), 0.0F);
        for (size_t lane = 0; lane < lanes; ++lane) {
            auto timing_start = Clock::now();
            const auto embeddings = build_slow_embeddings(config, weights, prompts[lane].matrix.data(), prompts[lane].steps);
            profile.slow_embedding_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            PrefillGraph prefill(runtime_, prompts[lane].steps, step.prefill_target_cache(static_cast<int64_t>(lane)));
            profile.graph_build_prefill_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            auto out = prefill.run(embeddings, profile);
            slow_logits[lane] = std::move(out.forward.logits);
            std::copy(out.forward.hidden.begin(), out.forward.hidden.end(),
                      slow_hidden.begin() + static_cast<std::ptrdiff_t>(lane * static_cast<size_t>(config.text.dim)));
            prefilled[lane] = prompts[lane].steps;
        }
        step.finish_prefill(prefilled);

        std::vector<BatchLane> state(lanes);
        for (size_t lane = 0; lane < lanes; ++lane) {
            state[lane].sample.seed = options[lane].seed;
            state[lane].sample.rng.seed(options[lane].seed);
            state[lane].sample.previous_main.assign(static_cast<size_t>(kRasWindow), 0);
            state[lane].active = true;
        }
        std::vector<engine::codecs::FishDacCodes> results(lanes);
        size_t remaining = lanes;
        const auto retire = [&](size_t lane, bool drop_last) {
            auto & lane_state = state[lane];
            lane_state.active = false;
            --remaining;
            // A length-limited lane discards its last frame, as generate() does.
            if (drop_last && !lane_state.generated.empty()) {
                lane_state.generated.resize(lane_state.generated.size() - static_cast<size_t>(config.fast.num_codebooks));
                --profile.generated_frames;
            }
            results[lane] = codes_from_frames(lane_state.generated);
            if (on_done) on_done(lane, results[lane]);
        };
        const auto keep_frames = [&]() {
            for (size_t lane = 0; lane < lanes; ++lane) {
                auto & lane_state = state[lane];
                if (!lane_state.active) {
                    continue;
                }
                ++lane_state.frames;
                if (lane_state.frame.front() == im_end_id()) {
                    retire(lane, false);
                    continue;
                }
                append_frame(lane_state.generated, lane_state.frame);
                ++profile.generated_frames;
            }
        };

        sample_frames_batch(slow_logits, slow_hidden, options, state, false, profile);
        keep_frames();
        std::vector<float> inputs(static_cast<size_t>(batch * config.text.dim), 0.0F);
        std::vector<bool> active(static_cast<size_t>(batch), false);
        BatchStepGraph::Output step_out;
        const auto & full = config;
        const int64_t sem_begin = std::max<int64_t>(0, full.semantic_start_token_id);
        const int64_t sem_end = std::min<int64_t>(full.text.vocab_size - 1, full.semantic_end_token_id);
        while (remaining > 0) {
            for (size_t lane = 0; lane < lanes; ++lane) {
                if (state[lane].active && state[lane].frames >= max_new_tokens[lane]) {
                    retire(lane, true);
                }
            }
            if (remaining == 0) {
                break;
            }
            auto timing_start = Clock::now();
            std::fill(inputs.begin(), inputs.end(), 0.0F);
            std::fill(active.begin(), active.end(), false);
            for (size_t lane = 0; lane < lanes; ++lane) {
                if (!state[lane].active) {
                    continue;
                }
                active[lane] = true;
                const auto input = build_slow_embedding_for_frame(config, weights, state[lane].frame);
                std::copy(input.begin(), input.end(),
                          inputs.begin() + static_cast<std::ptrdiff_t>(lane * static_cast<size_t>(config.text.dim)));
            }
            profile.slow_embedding_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            step.run(inputs, active, profile, step_out);
            // Each lane's semantic logits (and im_end) at their vocabulary positions; apply_semantic_bias masks the rest.
            const int64_t rows = step.lm_rows();
            const int64_t row_begin = step.lm_row_begin();
            for (size_t lane = 0; lane < lanes; ++lane) {
                if (!state[lane].active) {
                    continue;
                }
                auto & logits = slow_logits[lane];
                logits.assign(static_cast<size_t>(full.text.vocab_size), -std::numeric_limits<float>::infinity());
                const float * lane_rows = step_out.logits.data() + lane * static_cast<size_t>(rows);
                if (sem_end >= sem_begin) {
                    std::copy_n(lane_rows + (sem_begin - row_begin), sem_end - sem_begin + 1, logits.begin() + sem_begin);
                }
                const int64_t im_end = full.im_end_token_id;
                if (im_end >= 0 && im_end < full.text.vocab_size && (im_end < sem_begin || im_end > sem_end)) {
                    logits[static_cast<size_t>(im_end)] = lane_rows[im_end - row_begin];
                }
            }
            sample_frames_batch(slow_logits, step_out.hidden, options, state, true, profile);
            keep_frames();
        }
        engine::debug::trace_log_scalar("fish_audio.ar.batch.size", batch);
        engine::debug::trace_log_scalar("fish_audio.ar.batch.sequences", static_cast<int64_t>(lanes));
        engine::debug::trace_log_scalar("fish_audio.ar.batch.attention_steps", capacity);
        log_profile(profile);
        return results;
#endif
    }

    void release_runtime_graphs() {
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
        batch_step_graph_.reset();
        batch_fast_graph_.reset();
#endif
        prefill_graph_.reset();
        step_graph_.reset();
        fast_graph_.reset();
    }

private:
    class PrefillGraph {
    public:
        PrefillGraph(
            std::shared_ptr<const FishDualARWeightsRuntime> runtime,
            int64_t steps,
            FishPrefillCacheTarget target_cache)
            : runtime_(std::move(runtime)),
              steps_(steps),
              target_cache_(std::move(target_cache)) {
            const auto & assets = runtime_->assets();
            const auto & config = assets.config.text;
            if (target_cache_.keys.size() != runtime_->weights().slow_layers.size() ||
                target_cache_.values.size() != runtime_->weights().slow_layers.size()) {
                throw std::runtime_error("Fish Audio prefill target cache layer count mismatch");
            }
            ggml_init_params params{runtime_->graph_arena_bytes(), nullptr, true};
            ctx_.reset(ggml_init(params));
            if (ctx_ == nullptr) {
                throw std::runtime_error("failed to initialize Fish Audio AR prefill context");
            }
            core::ModuleBuildContext ctx{ctx_.get(), "fish_audio.ar.prefill", runtime_->backend_type()};
            auto input = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, steps_, config.dim}));
            input_ = input.tensor;
            positions_ = ggml_new_tensor_1d(ctx_.get(), GGML_TYPE_I32, steps_);
            auto positions_value = core::wrap_tensor(positions_, core::TensorShape::from_dims({steps_}), GGML_TYPE_I32);
            constants_ = std::make_unique<core::ConstantTensorCache>(
                runtime_->backend(),
                runtime_->threads(),
                "fish_audio.ar.prefill.constants",
                256ull * 1024ull * 1024ull);
            constants_->begin_graph();
            auto decoder = build_fish_causal_decoder(
                ctx,
                *constants_,
                input,
                positions_value,
                bind_slow_weights(*constants_, runtime_->weights(), config),
                make_slow_decoder_config(config, runtime_->backend_type()),
                assets.config.norm_fastlayer_input);
            graph_ = ggml_new_graph_custom(ctx_.get(), 65536, false);
            for (size_t layer_index = 0; layer_index < decoder.state.layers.size(); ++layer_index) {
                const auto & layer = decoder.state.layers[layer_index];
                if (!layer.key.has_value() || !layer.value.has_value()) {
                    throw std::runtime_error("Fish Audio prefill decoder did not produce K/V state");
                }
                auto key_dest = runtime::view_transformer_kv_cache_steps(
                    ctx,
                    target_cache_.keys[layer_index],
                    0,
                    steps_,
                    config.n_local_heads,
                    config.head_dim,
                    "Fish Audio prefill key cache",
                    target_cache_.keys[layer_index].type,
                    target_cache_.lane);
                auto value_dest = runtime::view_transformer_kv_cache_steps(
                    ctx,
                    target_cache_.values[layer_index],
                    0,
                    steps_,
                    config.n_local_heads,
                    config.head_dim,
                    "Fish Audio prefill value cache",
                    target_cache_.values[layer_index].type,
                    target_cache_.lane);
                ggml_build_forward_expand(graph_, ggml_cpy(ctx_.get(), layer.key->tensor, key_dest.tensor));
                ggml_build_forward_expand(graph_, ggml_cpy(ctx_.get(), layer.value->tensor, value_dest.tensor));
            }
            hidden_ = decoder.hidden.tensor;
            logits_ = decoder.logits.tensor;
            ggml_set_output(hidden_);
            ggml_set_output(logits_);
            ggml_build_forward_expand(graph_, logits_);
            ggml_build_forward_expand(graph_, hidden_);
            constants_->finish_graph();
            constants_->ensure_uploaded();
            gallocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(runtime_->backend()));
            if (gallocr_ == nullptr ||
                !ggml_gallocr_reserve(gallocr_, graph_) ||
                !ggml_gallocr_alloc_graph(gallocr_, graph_)) {
                throw std::runtime_error("failed to allocate Fish Audio AR prefill graph");
            }
            auto positions = modules::decoder_position_ids(steps_);
            ggml_backend_tensor_set(positions_, positions.data(), 0, positions.size() * sizeof(int32_t));
        }

        ~PrefillGraph() {
            core::release_backend_graph_resources(runtime_->backend(), graph_);
            if (gallocr_ != nullptr) {
                ggml_gallocr_free(gallocr_);
            }
        }

        SlowPrefillOutput run(const std::vector<float> & embeddings, FishARProfile & profile) {
            const auto & config = runtime_->assets().config.text;
            if (static_cast<int64_t>(embeddings.size()) != steps_ * config.dim) {
                throw std::runtime_error("Fish Audio prefill embedding size mismatch");
            }
            ++profile.prefill_runs;
            auto timing_start = Clock::now();
            ggml_backend_tensor_set(input_, embeddings.data(), 0, embeddings.size() * sizeof(float));
            profile.prefill_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            core::set_backend_threads(runtime_->backend(), runtime_->threads());
            timing_start = Clock::now();
            const ggml_status status = core::compute_backend_graph(runtime_->backend(), graph_, nullptr, "fish_audio.ar.prefill");
            ggml_backend_synchronize(runtime_->backend());
            profile.prefill_graph_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Fish Audio AR prefill graph compute failed");
            }
            SlowPrefillOutput out;
            out.forward.logits.resize(static_cast<size_t>(config.vocab_size));
            out.forward.hidden.resize(static_cast<size_t>(config.dim));
            timing_start = Clock::now();
            ggml_backend_tensor_get(logits_, out.forward.logits.data(), 0, out.forward.logits.size() * sizeof(float));
            ggml_backend_tensor_get(hidden_, out.forward.hidden.data(), 0, out.forward.hidden.size() * sizeof(float));
            profile.prefill_output_read_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            return out;
        }

        int64_t steps() const noexcept { return steps_; }

    private:
        std::shared_ptr<const FishDualARWeightsRuntime> runtime_;
        int64_t steps_ = 0;
        std::unique_ptr<ggml_context, GgmlContextDeleter> ctx_;
        ggml_tensor * input_ = nullptr;
        ggml_tensor * positions_ = nullptr;
        ggml_tensor * hidden_ = nullptr;
        ggml_tensor * logits_ = nullptr;
        ggml_cgraph * graph_ = nullptr;
        ggml_gallocr_t gallocr_ = nullptr;
        std::unique_ptr<core::ConstantTensorCache> constants_;
        FishPrefillCacheTarget target_cache_;
    };

    class StepGraph {
    public:
        // semantic_head: the graph projects only onto the lm_head rows the sampler can pick (the
        // semantic range and im_end), and only run(..., semantic_only = true) may be used.
        StepGraph(std::shared_ptr<const FishDualARWeightsRuntime> runtime, int64_t cache_steps, bool semantic_head = false)
            : runtime_(std::move(runtime)),
              cache_steps_(cache_steps) {
            ggml_init_params state_params{8ull * 1024ull * 1024ull, nullptr, true};
            state_ctx_.reset(ggml_init(state_params));
            if (state_ctx_ == nullptr) {
                throw std::runtime_error("failed to initialize Fish Audio AR step state context");
            }
            const auto & assets = runtime_->assets();
            const auto & config = assets.config.text;
            input_ = ggml_new_tensor_3d(state_ctx_.get(), GGML_TYPE_F32, config.dim, 1, 1);
            position_ = ggml_new_tensor_1d(state_ctx_.get(), GGML_TYPE_I32, 1);
            cache_slot_ = ggml_new_tensor_1d(state_ctx_.get(), GGML_TYPE_I32, 1);
            mask_ = ggml_new_tensor_4d(state_ctx_.get(), GGML_TYPE_F16, cache_steps_, 1, 1, 1);
            std::vector<core::TensorValue> cache_keys;
            std::vector<core::TensorValue> cache_values;
            cache_keys.reserve(runtime_->weights().slow_layers.size());
            cache_values.reserve(runtime_->weights().slow_layers.size());
            const ggml_type cache_type = fish_kv_cache_type(runtime_->backend_type());
            for (size_t layer = 0; layer < runtime_->weights().slow_layers.size(); ++layer) {
                cache_keys.push_back(core::wrap_tensor(
                    ggml_new_tensor_4d(
                        state_ctx_.get(),
                        cache_type,
                        config.head_dim,
                        config.n_local_heads,
                        cache_steps_,
                        1),
                    core::TensorShape::from_dims({1, cache_steps_, config.n_local_heads, config.head_dim}),
                    cache_type));
                cache_values.push_back(core::wrap_tensor(
                    ggml_new_tensor_4d(
                        state_ctx_.get(),
                        cache_type,
                        config.head_dim,
                        config.n_local_heads,
                        cache_steps_,
                        1),
                    core::TensorShape::from_dims({1, cache_steps_, config.n_local_heads, config.head_dim}),
                    cache_type));
            }
            state_buffer_ = ggml_backend_alloc_ctx_tensors(state_ctx_.get(), runtime_->backend());
            if (state_buffer_ == nullptr) {
                throw std::runtime_error("failed to allocate Fish Audio AR step state tensors");
            }

            lm_row_begin_ = 0;
            lm_rows_ = config.vocab_size;
            if (semantic_head) {
                std::tie(lm_row_begin_, lm_rows_) = semantic_lm_rows(assets.config);
            }
            // Keep KV storage separate from the current request's attention extent.
            const int64_t step_elems = config.n_local_heads * config.head_dim;
            runtime::TransformerKVCacheOptions cache_options;
            cache_options.lazy_import_scratch = true;
            cache_options.allow_bf16_storage = cache_type == GGML_TYPE_BF16;
            cache_options.allow_f16_storage = cache_type == GGML_TYPE_F16;
            cache_ = runtime::TransformerKVCache(cache_steps_, step_elems, cache_keys, cache_values, cache_options);
            ggml_backend_buffer_clear(state_buffer_, 0);
            gallocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(runtime_->backend()));
            prepare_attention(cache_steps_);
            mask_scratch_.assign(static_cast<size_t>(cache_steps_), ggml_fp32_to_fp16(-INFINITY));
        }

        ~StepGraph() {
            core::release_backend_graph_resources(runtime_->backend(), graph_, true);
            if (gallocr_ != nullptr) {
                ggml_gallocr_free(gallocr_);
            }
            if (state_buffer_ != nullptr) {
                ggml_backend_buffer_free(state_buffer_);
            }
        }

        int64_t cache_steps() const noexcept { return cache_steps_; }
        bool semantic_head() const noexcept { return lm_rows_ != runtime_->assets().config.text.vocab_size; }
        int64_t attention_steps() const noexcept { return attention_steps_; }

        FishPrefillCacheTarget prefill_target_cache() const {
            FishPrefillCacheTarget out;
            out.keys.reserve(runtime_->weights().slow_layers.size());
            out.values.reserve(runtime_->weights().slow_layers.size());
            for (size_t layer = 0; layer < runtime_->weights().slow_layers.size(); ++layer) {
                out.keys.push_back(cache_.key_tensor(layer));
                out.values.push_back(cache_.value_tensor(layer));
            }
            return out;
        }

        void finish_prefill(int64_t steps) {
            cache_.retain_prefix(0);
            cache_.advance_after_direct_append(steps);
            const auto masked = ggml_fp32_to_fp16(-INFINITY);
            const auto visible = ggml_fp32_to_fp16(0.0F);
            std::fill(mask_scratch_.begin(), mask_scratch_.end(), masked);
            for (int64_t i = 0; i < cache_.valid_steps(); ++i) {
                mask_scratch_[static_cast<size_t>(i)] = visible;
            }
            ggml_backend_tensor_set(mask_, mask_scratch_.data(), 0, mask_scratch_.size() * sizeof(ggml_fp16_t));
        }

        // semantic_only: read back only the logits the sampler can pick (the semantic
        // range and im_end; apply_semantic_bias masks every other entry to -inf), and
        // queue the small uploads instead of waiting on each.
        SlowForwardOutput run(const std::vector<float> & embedding, FishARProfile & profile, bool semantic_only = false) {
            if (semantic_only) {
                return run_semantic_only(embedding, profile);
            }
            if (semantic_head()) {
                throw std::runtime_error("Fish Audio step graph with a semantic lm_head needs semantic_only");
            }
            const auto & config = runtime_->assets().config.text;
            if (static_cast<int64_t>(embedding.size()) != config.dim) {
                throw std::runtime_error("Fish Audio step embedding size mismatch");
            }
            if (cache_.valid_steps() >= cache_steps_) {
                throw std::runtime_error("Fish Audio step cache exceeds capacity");
            }
            ++profile.step_runs;
            auto timing_start = Clock::now();
            const int32_t pos = static_cast<int32_t>(cache_.current_end());
            ggml_backend_tensor_set(position_, &pos, 0, sizeof(pos));
            const int32_t cache_slot = static_cast<int32_t>(cache_.valid_steps());
            ggml_backend_tensor_set(cache_slot_, &cache_slot, 0, sizeof(cache_slot));
            const auto visible = ggml_fp32_to_fp16(0.0F);
            mask_scratch_[static_cast<size_t>(cache_.valid_steps())] = visible;
            ggml_backend_tensor_set(
                mask_,
                &visible,
                static_cast<size_t>(cache_.valid_steps()) * sizeof(ggml_fp16_t),
                sizeof(ggml_fp16_t));
            profile.step_mask_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            ggml_backend_tensor_set(input_, embedding.data(), 0, embedding.size() * sizeof(float));
            profile.step_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            core::set_backend_threads(runtime_->backend(), runtime_->threads());
            timing_start = Clock::now();
            const ggml_status status = core::compute_backend_graph(runtime_->backend(), graph_, nullptr, "fish_audio.ar.step");
            ggml_backend_synchronize(runtime_->backend());
            profile.step_graph_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Fish Audio AR step graph compute failed");
            }
            cache_.advance_after_direct_append(1);
            SlowForwardOutput out;
            out.logits.resize(static_cast<size_t>(config.vocab_size));
            out.hidden.resize(static_cast<size_t>(config.dim));
            timing_start = Clock::now();
            ggml_backend_tensor_get(logits_, out.logits.data(), 0, out.logits.size() * sizeof(float));
            ggml_backend_tensor_get(hidden_, out.hidden.data(), 0, out.hidden.size() * sizeof(float));
            profile.step_output_read_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            return out;
        }

        SlowForwardOutput run_semantic_only(const std::vector<float> & embedding, FishARProfile & profile) {
            const auto & full = runtime_->assets().config;
            const auto & config = full.text;
            if (static_cast<int64_t>(embedding.size()) != config.dim) {
                throw std::runtime_error("Fish Audio step embedding size mismatch");
            }
            if (cache_.valid_steps() >= cache_steps_) {
                throw std::runtime_error("Fish Audio step cache exceeds capacity");
            }
            ggml_backend_t backend = runtime_->backend();
            ++profile.step_runs;
            auto timing_start = Clock::now();
            const bool metal_direct = runtime_->backend_type() == core::BackendType::Metal;
            const int32_t pos = static_cast<int32_t>(cache_.current_end());
            const int32_t cache_slot = static_cast<int32_t>(cache_.valid_steps());
            const auto visible = ggml_fp32_to_fp16(0.0F);
            mask_scratch_[static_cast<size_t>(cache_.valid_steps())] = visible;
            const size_t mask_offset = static_cast<size_t>(cache_.valid_steps()) * sizeof(ggml_fp16_t);
            if (metal_direct) {
                // ggml_backend_tensor_set is synchronous on all Metal devices; on Apple Silicon unified
                // memory it is a direct memcpy, avoiding per-scalar MTLBuffer/blit allocations.
                ggml_backend_tensor_set(position_, &pos, 0, sizeof(pos));
                ggml_backend_tensor_set(cache_slot_, &cache_slot, 0, sizeof(cache_slot));
                ggml_backend_tensor_set(mask_, &visible, mask_offset, sizeof(ggml_fp16_t));
            } else {
                // Pageable host-to-device async copies return once the source is staged.
                ggml_backend_tensor_set_async(backend, position_, &pos, 0, sizeof(pos));
                ggml_backend_tensor_set_async(backend, cache_slot_, &cache_slot, 0, sizeof(cache_slot));
                ggml_backend_tensor_set_async(backend, mask_, &visible, mask_offset, sizeof(ggml_fp16_t));
            }
            profile.step_mask_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            if (metal_direct) {
                ggml_backend_tensor_set(input_, embedding.data(), 0, embedding.size() * sizeof(float));
            } else {
                ggml_backend_tensor_set_async(backend, input_, embedding.data(), 0, embedding.size() * sizeof(float));
            }
            profile.step_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            if (metal_direct) {
                core::set_backend_threads(backend, runtime_->threads());
            }
            timing_start = Clock::now();
            const ggml_status status = core::compute_backend_graph(backend, graph_, nullptr, "fish_audio.ar.step");
            if (metal_direct) {
                ggml_backend_synchronize(backend);
            }
            profile.step_graph_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Fish Audio AR step graph compute failed");
            }
            cache_.advance_after_direct_append(1);
            SlowForwardOutput out;
            out.logits.assign(static_cast<size_t>(config.vocab_size), -std::numeric_limits<float>::infinity());
            out.hidden.resize(static_cast<size_t>(config.dim));
            timing_start = Clock::now();
            const int64_t begin = std::max<int64_t>(0, full.semantic_start_token_id);
            const int64_t end = std::min<int64_t>(config.vocab_size - 1, full.semantic_end_token_id);
            if (end >= begin) {
                ggml_backend_tensor_get(
                    logits_,
                    out.logits.data() + begin,
                    static_cast<size_t>(begin - lm_row_begin_) * sizeof(float),
                    static_cast<size_t>(end - begin + 1) * sizeof(float));
            }
            const int64_t im_end = full.im_end_token_id;
            if (im_end >= 0 && im_end < config.vocab_size && (im_end < begin || im_end > end)) {
                ggml_backend_tensor_get(
                    logits_, out.logits.data() + im_end, static_cast<size_t>(im_end - lm_row_begin_) * sizeof(float),
                    sizeof(float));
            }
            ggml_backend_tensor_get(hidden_, out.hidden.data(), 0, out.hidden.size() * sizeof(float));
            profile.step_output_read_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            return out;
        }

        void prepare_attention(int64_t steps) {
            core::release_backend_graph_resources(runtime_->backend(), graph_, true);
            graph_ = nullptr;
            attention_steps_ = 0;
            graph_ctx_.reset();
            ggml_init_params graph_params{runtime_->graph_arena_bytes(), nullptr, true};
            graph_ctx_.reset(ggml_init(graph_params));
            if (graph_ctx_ == nullptr) {
                throw std::runtime_error("failed to initialize Fish Audio AR step context");
            }
            const auto & assets = runtime_->assets();
            const auto & config = assets.config.text;
            auto cache = prefill_target_cache();
            core::ModuleBuildContext ctx{graph_ctx_.get(), "fish_audio.ar.step", runtime_->backend_type()};
            auto input = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, 1, config.dim}));
            input = core::wrap_tensor(ggml_cpy(ctx.ggml, input_, input.tensor), input.shape, input.type);
            auto position_value = core::wrap_tensor(position_, core::TensorShape::from_dims({1}), GGML_TYPE_I32);
            auto cache_slot_value = core::wrap_tensor(cache_slot_, core::TensorShape::from_dims({1}), GGML_TYPE_I32);
            auto * mask = steps == cache_steps_ ? mask_ : ggml_view_1d(ctx.ggml, mask_, steps, 0);
            auto mask_value = core::wrap_tensor(mask, core::TensorShape::from_dims({1, 1, 1, steps}), GGML_TYPE_F16);
            // Slice before cache update/casting too: those operations must see
            // the same logical shape before and after backing storage grows.
            if (steps < cache_steps_) {
                for (size_t layer = 0; layer < cache.keys.size(); ++layer) {
                    cache.keys[layer] = runtime::view_transformer_kv_cache_steps(
                        ctx, cache.keys[layer], 0, steps, config.n_local_heads, config.head_dim,
                        "Fish Audio step key cache", cache.keys[layer].type);
                    cache.values[layer] = runtime::view_transformer_kv_cache_steps(
                        ctx, cache.values[layer], 0, steps, config.n_local_heads, config.head_dim,
                        "Fish Audio step value cache", cache.values[layer].type);
                }
            }
            auto * graph = ggml_new_graph_custom(graph_ctx_.get(), 65536, false);
            auto & constants = runtime_->slow_step_constants();
            constants.begin_graph();
            auto decoder = build_fish_static_decoder(
                ctx,
                graph,
                input,
                position_value,
                bind_slow_weights(constants, runtime_->weights(), config),
                make_slow_decoder_config(config, runtime_->backend_type()),
                steps,
                mask_value,
                cache_slot_value,
                cache.keys,
                cache.values,
                assets.config.norm_fastlayer_input,
                lm_row_begin_,
                lm_rows_);
            ggml_set_output(decoder.hidden.tensor);
            ggml_set_output(decoder.logits.tensor);
            ggml_build_forward_expand(graph, decoder.logits.tensor);
            ggml_build_forward_expand(graph, decoder.hidden.tensor);
            constants.finish_graph();
            constants.ensure_uploaded();
            if (gallocr_ == nullptr ||
                !ggml_gallocr_reserve(gallocr_, graph) ||
                !ggml_gallocr_alloc_graph(gallocr_, graph)) {
                throw std::runtime_error("failed to allocate Fish Audio AR step tensors");
            }
            graph_ = graph;
            hidden_ = decoder.hidden.tensor;
            logits_ = decoder.logits.tensor;
            attention_steps_ = steps;
        }

    private:
        std::shared_ptr<const FishDualARWeightsRuntime> runtime_;
        int64_t cache_steps_ = 0;
        int64_t lm_row_begin_ = 0;
        int64_t lm_rows_ = 0;
        std::unique_ptr<ggml_context, GgmlContextDeleter> state_ctx_;
        std::unique_ptr<ggml_context, GgmlContextDeleter> graph_ctx_;
        ggml_tensor * input_ = nullptr;
        ggml_tensor * position_ = nullptr;
        ggml_tensor * cache_slot_ = nullptr;
        ggml_tensor * mask_ = nullptr;
        ggml_cgraph * graph_ = nullptr;
        ggml_tensor * hidden_ = nullptr;
        ggml_tensor * logits_ = nullptr;
        int64_t attention_steps_ = 0;
        runtime::TransformerKVCache cache_;
        std::vector<ggml_fp16_t> mask_scratch_;
        ggml_gallocr_t gallocr_ = nullptr;
        ggml_backend_buffer_t state_buffer_ = nullptr;
    };

    class FastGraph {
    public:
        explicit FastGraph(std::shared_ptr<const FishDualARWeightsRuntime> runtime)
            : runtime_(std::move(runtime)) {
            // Release everything acquired so far if initialization throws part-way.
            ReleaseGuard guard(this);
            ggml_init_params state_params{8ull * 1024ull * 1024ull, nullptr, true};
            state_ctx_.reset(ggml_init(state_params));
            if (state_ctx_ == nullptr) {
                throw std::runtime_error("failed to initialize Fish Audio fast AR state context");
            }
            ggml_init_params graph_params{runtime_->graph_arena_bytes(), nullptr, true};
            graph_ctx_.reset(ggml_init(graph_params));
            if (graph_ctx_ == nullptr) {
                throw std::runtime_error("failed to initialize Fish Audio fast AR context");
            }
            const auto & config = runtime_->assets().config.fast;
            const auto & weights = runtime_->weights();
            input_ = ggml_new_tensor_3d(state_ctx_.get(), GGML_TYPE_F32, config.dim, 1, 1);
            position_ = ggml_new_tensor_1d(state_ctx_.get(), GGML_TYPE_I32, 1);
            mask_ = ggml_new_tensor_4d(state_ctx_.get(), GGML_TYPE_F16, config.num_codebooks, 1, 1, 1);
            const auto pair_projection_supported = [&](const ggml_tensor * weight) {
                return weight && weight->type == GGML_TYPE_Q8_0 &&
                    !ggml_is_transposed(weight) &&
                    core::supports_metal_q8_0_pair(runtime_->backend(), weight->ne[0], weight->ne[1]);
            };
            const bool pair_supported =
                runtime_->backend_type() == core::BackendType::Metal &&
                config.num_codebooks >= 2 && !weights.fast_layers.empty() &&
                std::all_of(
                    weights.fast_layers.begin(),
                    weights.fast_layers.end(),
                    [&](const FishLayerWeights & layer) {
                        return pair_projection_supported(layer.qkv_proj.tensor) &&
                            pair_projection_supported(layer.o_proj.tensor) &&
                            pair_projection_supported(layer.gate_up_proj.tensor) &&
                            pair_projection_supported(layer.down_proj.tensor);
                    });
            if (pair_supported) {
                pair_input_ = ggml_new_tensor_3d(state_ctx_.get(), GGML_TYPE_F32, config.dim, 2, 1);
                pair_positions_ = ggml_new_tensor_1d(state_ctx_.get(), GGML_TYPE_I32, 2);
                pair_mask_ = ggml_new_tensor_4d(state_ctx_.get(), GGML_TYPE_F16, config.num_codebooks, 2, 1, 1);
            }
            std::vector<core::TensorValue> cache_keys;
            std::vector<core::TensorValue> cache_values;
            cache_keys.reserve(weights.fast_layers.size());
            cache_values.reserve(weights.fast_layers.size());
            const ggml_type cache_type = fish_kv_cache_type(runtime_->backend_type());
            for (size_t layer = 0; layer < weights.fast_layers.size(); ++layer) {
                cache_keys.push_back(core::wrap_tensor(
                    ggml_new_tensor_4d(
                        state_ctx_.get(),
                        cache_type,
                        config.head_dim,
                        config.n_local_heads,
                        config.num_codebooks,
                        1),
                    core::TensorShape::from_dims({1, config.num_codebooks, config.n_local_heads, config.head_dim}),
                    cache_type));
                cache_values.push_back(core::wrap_tensor(
                    ggml_new_tensor_4d(
                        state_ctx_.get(),
                        cache_type,
                        config.head_dim,
                        config.n_local_heads,
                        config.num_codebooks,
                        1),
                    core::TensorShape::from_dims({1, config.num_codebooks, config.n_local_heads, config.head_dim}),
                    cache_type));
            }
            state_buffer_.reset(ggml_backend_alloc_ctx_tensors(state_ctx_.get(), runtime_->backend()));
            if (state_buffer_ == nullptr) {
                throw std::runtime_error("failed to allocate Fish Audio fast AR state tensors");
            }
            for (const auto & cache : cache_keys) {
                std::vector<uint8_t> zeros(static_cast<size_t>(ggml_nbytes(cache.tensor)), 0);
                ggml_backend_tensor_set(cache.tensor, zeros.data(), 0, zeros.size());
            }
            for (const auto & cache : cache_values) {
                std::vector<uint8_t> zeros(static_cast<size_t>(ggml_nbytes(cache.tensor)), 0);
                ggml_backend_tensor_set(cache.tensor, zeros.data(), 0, zeros.size());
            }
            if (pair_supported) {
                const int32_t pair_rows[2] = {0, 1};
                ggml_backend_tensor_set(pair_positions_, pair_rows, 0, sizeof(pair_rows));
                const size_t codebooks = static_cast<size_t>(config.num_codebooks);
                std::vector<ggml_fp16_t> pair_mask_data(codebooks * 2, ggml_fp32_to_fp16(-INFINITY));
                const auto visible = ggml_fp32_to_fp16(0.0F);
                pair_mask_data[0] = visible;
                pair_mask_data[codebooks] = visible;
                pair_mask_data[codebooks + 1] = visible;
                ggml_backend_tensor_set(
                    pair_mask_, pair_mask_data.data(), 0, pair_mask_data.size() * sizeof(ggml_fp16_t));
            }

            core::ModuleBuildContext ctx{graph_ctx_.get(), "fish_audio.ar.fast", runtime_->backend_type()};
            auto input = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, 1, config.dim}));
            input = core::wrap_tensor(ggml_cpy(ctx.ggml, input_, input.tensor), input.shape, input.type);
            auto position_value = core::wrap_tensor(position_, core::TensorShape::from_dims({1}), GGML_TYPE_I32);
            auto mask_value = core::wrap_tensor(mask_, core::TensorShape::from_dims({1, 1, 1, config.num_codebooks}), GGML_TYPE_F16);
            graph_ = ggml_new_graph_custom(graph_ctx_.get(), 32768, false);
            auto & constants = runtime_->fast_constants();
            constants.begin_graph();
            modules::CausalDecoderWeights decoder_weights;
            decoder_weights.stack.layers.reserve(weights.fast_layers.size());
            for (const auto & layer : weights.fast_layers) {
                decoder_weights.stack.layers.push_back(bind_fast_layer(constants, layer, config));
            }
            decoder_weights.final_norm = binding::norm_data(constants, weights.fast_norm);
            decoder_weights.lm_head = binding::linear_data(constants, weights.fast_output);
            const bool metal_cache_only_init =
                runtime_->backend_type() == core::BackendType::Metal && !weights.fast_layers.empty();
            if (metal_cache_only_init) {
                init_graph_ = ggml_new_graph_custom(graph_ctx_.get(), 32768, false);
                if (pair_supported) {
                    auto pair_input = core::make_tensor(
                        ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, 2, config.dim}));
                    pair_input = core::wrap_tensor(
                        ggml_cpy(ctx.ggml, pair_input_, pair_input.tensor), pair_input.shape, pair_input.type);
                    auto pair_positions = core::wrap_tensor(
                        pair_positions_, core::TensorShape::from_dims({2}), GGML_TYPE_I32);
                    auto pair_mask = core::wrap_tensor(
                        pair_mask_,
                        core::TensorShape::from_dims({1, 1, 2, config.num_codebooks}),
                        GGML_TYPE_F16);
                    auto pair_config = make_fast_decoder_config(config, runtime_->backend_type());
                    pair_config.stack.runtime.projection.metal_q8_0_pair_lowering = true;
                    auto pair_decoder = build_fish_static_decoder(
                        ctx,
                        init_graph_,
                        pair_input,
                        pair_positions,
                        decoder_weights,
                        pair_config,
                        config.num_codebooks,
                        pair_mask,
                        pair_positions,
                        cache_keys,
                        cache_values,
                        true,
                        0,
                        -1,
                        FishStaticDecoderOutputMode::BlockLastRow);
                    pair_logits_ = pair_decoder.logits.tensor;
                    ggml_set_output(pair_logits_);
                    ggml_build_forward_expand(init_graph_, pair_logits_);
                } else {
                    auto init_input =
                        core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, 1, config.dim}));
                    init_input = core::wrap_tensor(
                        ggml_cpy(ctx.ggml, input_, init_input.tensor), init_input.shape, init_input.type);
                    // Step 0 only fills the static KV cache; its hidden output and logits are
                    // never read, so skip the final norm, lm_head and the last layer tail.
                    auto init_decoder = build_fish_static_decoder(
                        ctx,
                        init_graph_,
                        init_input,
                        position_value,
                        decoder_weights,
                        make_fast_decoder_config(config, runtime_->backend_type()),
                        config.num_codebooks,
                        mask_value,
                        position_value,
                        cache_keys,
                        cache_values,
                        true,
                        0,
                        -1,
                        FishStaticDecoderOutputMode::CacheOnly);
                    (void) init_decoder;
                }
            }
            auto decoder = build_fish_static_decoder(
                ctx,
                graph_,
                input,
                position_value,
                decoder_weights,
                make_fast_decoder_config(config, runtime_->backend_type()),
                config.num_codebooks,
                mask_value,
                position_value,
                std::move(cache_keys),
                std::move(cache_values),
                true);
            logits_ = decoder.logits.tensor;
            ggml_set_output(logits_);
            ggml_build_forward_expand(graph_, logits_);
            constants.finish_graph();
            constants.ensure_uploaded();
            gallocr_.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(runtime_->backend())));
            if (gallocr_ == nullptr ||
                !ggml_gallocr_reserve(gallocr_.get(), graph_) ||
                !ggml_gallocr_alloc_graph(gallocr_.get(), graph_)) {
                throw std::runtime_error("failed to allocate Fish Audio fast AR graph");
            }
            if (metal_cache_only_init) {
                init_gallocr_.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(runtime_->backend())));
                if (init_gallocr_ == nullptr ||
                    !ggml_gallocr_reserve(init_gallocr_.get(), init_graph_) ||
                    !ggml_gallocr_alloc_graph(init_gallocr_.get(), init_graph_)) {
                    throw std::runtime_error("failed to allocate Fish Audio fast AR init graph");
                }
            }
            mask_scratch_.assign(static_cast<size_t>(config.num_codebooks), ggml_fp32_to_fp16(-INFINITY));
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
            if (device_fast_path_backend(runtime_->backend_type())) {
                hip_sampler_ = detail::hip_fast_sampler_create(static_cast<int32_t>(config.vocab_size));
                upload_fast_embeddings(hip_sampler_, *runtime_);
            }
#endif
#if defined(ENGINE_HAS_METAL_FISH_FAST_SAMPLER)
            if (runtime_->backend_type() == core::BackendType::Metal &&
                config.vocab_size > 0 &&
                config.vocab_size <= detail::kMetalFastSamplerMaxVocab &&
                config.num_codebooks >= 2 && init_graph_ != nullptr) {
                metal_sampler_.reset(detail::metal_fast_sampler_create(
                    ggml_backend_metal_get_device(runtime_->backend()),
                    ggml_backend_metal_get_queue(runtime_->backend()),
                    static_cast<int32_t>(config.vocab_size),
                    static_cast<int32_t>(config.dim),
                    static_cast<int32_t>(config.num_codebooks - 1)));
                if (metal_sampler_ != nullptr) {
                    std::vector<float> embedding_table(static_cast<size_t>(config.vocab_size * config.dim));
                    for (int64_t row = 0; row < config.vocab_size; ++row) {
                        copy_tensor_row_to_f32(
                            weights.fast_embedding_host,
                            row,
                            config.dim,
                            embedding_table.data() + static_cast<size_t>(row * config.dim));
                    }
                    detail::metal_fast_sampler_upload_embeddings(metal_sampler_.get(), embedding_table.data());
                    metal_logits_ = metal_tensor_buffer_view(logits_);
                    metal_input_ = metal_tensor_buffer_view(input_);
                    metal_position_ = metal_tensor_buffer_view(position_);
                    metal_mask_ = metal_tensor_buffer_view(mask_);
                    if (pair_logits_ != nullptr) {
                        metal_pair_logits_ = metal_tensor_buffer_view(pair_logits_);
                    }
                    if (metal_logits_.buffer == nullptr || metal_input_.buffer == nullptr ||
                        metal_position_.buffer == nullptr || metal_mask_.buffer == nullptr ||
                        (pair_logits_ != nullptr && metal_pair_logits_.buffer == nullptr)) {
                        metal_sampler_.reset();
                    }
                }
            }
#endif
            guard.dismiss();
        }

        ~FastGraph() { release_resources(); }

        void run_initial_step(const std::vector<float> & input, FishARProfile & profile) {
            const auto & config = runtime_->assets().config.fast;
            if (static_cast<int64_t>(input.size()) != config.dim) {
                throw std::runtime_error("Fish Audio fast AR input size mismatch");
            }
            ++profile.fast_runs;
            auto timing_start = Clock::now();
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
            if (hip_sampler_ != nullptr) {
                detail::hip_fast_sampler_prepare_step(
                    hip_sampler_,
                    0,
                    static_cast<int32_t>(config.num_codebooks),
                    static_cast<int32_t *>(position_->data),
                    mask_->data,
                    core::backend_cuda_stream(runtime_->backend()));
            } else
#endif
            {
                const int32_t pos = 0;
                ggml_backend_tensor_set(position_, &pos, 0, sizeof(pos));
                const auto visible = ggml_fp32_to_fp16(0.0F);
                std::fill(mask_scratch_.begin(), mask_scratch_.end(), ggml_fp32_to_fp16(-INFINITY));
                mask_scratch_[0] = visible;
                ggml_backend_tensor_set(mask_, mask_scratch_.data(), 0, mask_scratch_.size() * sizeof(ggml_fp16_t));
            }
            profile.fast_mask_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
            if (hip_sampler_ != nullptr) {
                // Nothing reads this step's output on the host: queue it, and let the
                // first top-k step's wait cover it. A pageable host-to-device copy
                // returns once the source is staged, so `input` may go out of scope.
                timing_start = Clock::now();
                ggml_backend_tensor_set_async(runtime_->backend(), input_, input.data(), 0, input.size() * sizeof(float));
                profile.fast_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
                timing_start = Clock::now();
                const ggml_status status = core::compute_backend_graph_async(runtime_->backend(), graph_, "fish_audio.ar.fast");
                profile.fast_graph_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
                if (status != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("Fish Audio fast AR graph compute failed");
                }
                return;
            }
#endif
            timing_start = Clock::now();
            ggml_backend_tensor_set(input_, input.data(), 0, input.size() * sizeof(float));
            profile.fast_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            core::set_backend_threads(runtime_->backend(), runtime_->threads());
            timing_start = Clock::now();
            const ggml_status status = core::compute_backend_graph(
                runtime_->backend(), init_graph_ != nullptr ? init_graph_ : graph_, nullptr, "fish_audio.ar.fast");
            ggml_backend_synchronize(runtime_->backend());
            profile.fast_graph_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Fish Audio fast AR graph compute failed");
            }
        }

        std::vector<float> run(const std::vector<float> & input, int64_t position, FishARProfile & profile) {
            const auto & config = runtime_->assets().config.fast;
            if (static_cast<int64_t>(input.size()) != config.dim) {
                throw std::runtime_error("Fish Audio fast AR input size mismatch");
            }
            ++profile.fast_runs;
            auto timing_start = Clock::now();
            const int32_t pos = static_cast<int32_t>(position);
            ggml_backend_tensor_set(position_, &pos, 0, sizeof(pos));
            const auto visible = ggml_fp32_to_fp16(0.0F);
            if (position == 0) {
                std::fill(mask_scratch_.begin(), mask_scratch_.end(), ggml_fp32_to_fp16(-INFINITY));
                mask_scratch_[0] = visible;
                ggml_backend_tensor_set(mask_, mask_scratch_.data(), 0, mask_scratch_.size() * sizeof(ggml_fp16_t));
            } else {
                mask_scratch_[static_cast<size_t>(position)] = visible;
                ggml_backend_tensor_set(
                    mask_,
                    &visible,
                    static_cast<size_t>(position) * sizeof(ggml_fp16_t),
                    sizeof(ggml_fp16_t));
            }
            profile.fast_mask_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            ggml_backend_tensor_set(input_, input.data(), 0, input.size() * sizeof(float));
            profile.fast_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            core::set_backend_threads(runtime_->backend(), runtime_->threads());
            timing_start = Clock::now();
            const ggml_status status = core::compute_backend_graph(runtime_->backend(), graph_, nullptr, "fish_audio.ar.fast");
            ggml_backend_synchronize(runtime_->backend());
            profile.fast_graph_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Fish Audio fast AR graph compute failed");
            }
            std::vector<float> logits(static_cast<size_t>(config.vocab_size), 0.0F);
            timing_start = Clock::now();
            ggml_backend_tensor_get(logits_, logits.data(), 0, logits.size() * sizeof(float));
            profile.fast_output_read_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            return logits;
        }

        bool has_pair() const noexcept { return pair_logits_ != nullptr; }

        // Positions 0 and 1 in one graph: input0 is position 0's hidden input and input1 is
        // position 1's embedding. The two-row block graph writes both cache slots and returns
        // the position-1 logits.
        std::vector<float> run_pair(
            const std::vector<float> & input0,
            const std::vector<float> & input1,
            FishARProfile & profile) {
            const auto & config = runtime_->assets().config.fast;
            if (pair_logits_ == nullptr) {
                throw std::runtime_error("Fish Audio fast AR pair graph is unavailable");
            }
            if (static_cast<int64_t>(input0.size()) != config.dim ||
                static_cast<int64_t>(input1.size()) != config.dim) {
                throw std::runtime_error("Fish Audio fast AR pair input size mismatch");
            }
            profile.fast_runs += 2;
            auto timing_start = Clock::now();
            // Seed the single-row mask for positions 2 onward as if positions 0 and 1 had run sequentially.
            const auto visible = ggml_fp32_to_fp16(0.0F);
            std::fill(mask_scratch_.begin(), mask_scratch_.end(), ggml_fp32_to_fp16(-INFINITY));
            mask_scratch_[0] = visible;
            mask_scratch_[1] = visible;
            ggml_backend_tensor_set(mask_, mask_scratch_.data(), 0, mask_scratch_.size() * sizeof(ggml_fp16_t));
            profile.fast_mask_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            ggml_backend_tensor_set(pair_input_, input0.data(), 0, input0.size() * sizeof(float));
            ggml_backend_tensor_set(
                pair_input_, input1.data(), input0.size() * sizeof(float), input1.size() * sizeof(float));
            profile.fast_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            core::set_backend_threads(runtime_->backend(), runtime_->threads());
            timing_start = Clock::now();
            const ggml_status status = core::compute_backend_graph(
                runtime_->backend(), init_graph_, nullptr, "fish_audio.ar.fast");
            ggml_backend_synchronize(runtime_->backend());
            profile.fast_graph_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Fish Audio fast AR pair graph compute failed");
            }
            std::vector<float> logits(static_cast<size_t>(config.vocab_size), 0.0F);
            timing_start = Clock::now();
            ggml_backend_tensor_get(pair_logits_, logits.data(), 0, logits.size() * sizeof(float));
            profile.fast_output_read_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            return logits;
        }

#if defined(ENGINE_HAS_METAL_FISH_FAST_SAMPLER)
        bool has_metal_sampler() const noexcept { return metal_sampler_ != nullptr; }

        // Runs the whole fast-AR frame with one wait on the Metal backend queue.
        // When paired Q8_0 lowering is available, init_graph_ runs positions 0+1
        // together and the sampler reads pair_logits_ directly for step 0;
        // otherwise init_graph_ fills position 0's KV cache and a GPU prepare
        // gathers semantic_code's embedding for step 1. The final sampler wait
        // plus synchronize bounds the frame so the next frame's host writes
        // happen while the GPU is idle.
        void run_metal_frame(
            const std::vector<float> & slow_hidden,
            int32_t semantic_code,
            int top_k,
            float temperature,
            float top_p,
            const std::vector<double> & uniforms,
            int64_t steps,
            std::vector<int32_t> & codes,
            FishARProfile & profile) {
            const auto & config = runtime_->assets().config.fast;
            if (metal_sampler_ == nullptr || init_graph_ == nullptr || graph_ == nullptr ||
                steps <= 0 || steps != config.num_codebooks - 1 ||
                static_cast<int64_t>(uniforms.size()) != steps ||
                static_cast<int64_t>(slow_hidden.size()) != config.dim ||
                semantic_code < 0 || semantic_code >= config.vocab_size) {
                throw std::runtime_error("Fish Audio Metal fast sampler path is unavailable");
            }
            ggml_backend_t backend = runtime_->backend();
            profile.fast_runs += config.num_codebooks;
            auto timing_start = Clock::now();
            int64_t first_single_step = 0;
            if (pair_logits_ != nullptr) {
                const auto semantic_embedding =
                    build_fast_embedding(runtime_->assets().config, runtime_->weights(), semantic_code);
                profile.fast_embedding_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
                timing_start = Clock::now();
                ggml_backend_tensor_set(pair_input_, slow_hidden.data(), 0, slow_hidden.size() * sizeof(float));
                ggml_backend_tensor_set(
                    pair_input_,
                    semantic_embedding.data(),
                    slow_hidden.size() * sizeof(float),
                    semantic_embedding.size() * sizeof(float));
                profile.fast_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
                core::set_backend_threads(backend, runtime_->threads());
                timing_start = Clock::now();
                const ggml_status status = core::compute_backend_graph_async(backend, init_graph_, "fish_audio.ar.fast");
                if (status != GGML_STATUS_SUCCESS) {
                    detail::metal_fast_sampler_wait(metal_sampler_.get());
                    ggml_backend_synchronize(backend);
                    throw std::runtime_error("Fish Audio Metal fast AR pair graph compute failed");
                }
                if (!detail::metal_fast_sampler_enqueue_step(
                        metal_sampler_.get(),
                        metal_pair_logits_.buffer,
                        metal_pair_logits_.offset,
                        top_k,
                        temperature,
                        top_p,
                        uniforms[0],
                        0,
                        steps > 1,
                        metal_input_.buffer,
                        metal_input_.offset,
                        metal_position_.buffer,
                        metal_position_.offset,
                        2,
                        metal_mask_.buffer,
                        metal_mask_.offset,
                        static_cast<int32_t>(config.num_codebooks))) {
                    detail::metal_fast_sampler_wait(metal_sampler_.get());
                    ggml_backend_synchronize(backend);
                    throw std::runtime_error("Fish Audio Metal fast sampler pair step enqueue failed");
                }
                first_single_step = 1;
            } else {
                const int32_t pos = 0;
                ggml_backend_tensor_set(position_, &pos, 0, sizeof(pos));
                const auto visible = ggml_fp32_to_fp16(0.0F);
                std::fill(mask_scratch_.begin(), mask_scratch_.end(), ggml_fp32_to_fp16(-INFINITY));
                mask_scratch_[0] = visible;
                ggml_backend_tensor_set(mask_, mask_scratch_.data(), 0, mask_scratch_.size() * sizeof(ggml_fp16_t));
                profile.fast_mask_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
                timing_start = Clock::now();
                ggml_backend_tensor_set(input_, slow_hidden.data(), 0, slow_hidden.size() * sizeof(float));
                profile.fast_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
                core::set_backend_threads(backend, runtime_->threads());
                timing_start = Clock::now();
                const ggml_status status = core::compute_backend_graph_async(backend, init_graph_, "fish_audio.ar.fast");
                if (status != GGML_STATUS_SUCCESS) {
                    detail::metal_fast_sampler_wait(metal_sampler_.get());
                    ggml_backend_synchronize(backend);
                    throw std::runtime_error("Fish Audio Metal fast AR init graph compute failed");
                }
                if (!detail::metal_fast_sampler_enqueue_prepare_from_code(
                        metal_sampler_.get(),
                        semantic_code,
                        metal_input_.buffer,
                        metal_input_.offset,
                        metal_position_.buffer,
                        metal_position_.offset,
                        1,
                        metal_mask_.buffer,
                        metal_mask_.offset,
                        static_cast<int32_t>(config.num_codebooks))) {
                    detail::metal_fast_sampler_wait(metal_sampler_.get());
                    ggml_backend_synchronize(backend);
                    throw std::runtime_error("Fish Audio Metal fast sampler prepare enqueue failed");
                }
            }
            for (int64_t k = first_single_step; k < steps; ++k) {
                const ggml_status status = core::compute_backend_graph_async(backend, graph_, "fish_audio.ar.fast");
                if (status != GGML_STATUS_SUCCESS) {
                    detail::metal_fast_sampler_wait(metal_sampler_.get());
                    ggml_backend_synchronize(backend);
                    throw std::runtime_error("Fish Audio Metal fast AR step graph compute failed");
                }
                if (!detail::metal_fast_sampler_enqueue_step(
                        metal_sampler_.get(),
                        metal_logits_.buffer,
                        metal_logits_.offset,
                        top_k,
                        temperature,
                        top_p,
                        uniforms[static_cast<size_t>(k)],
                        static_cast<int32_t>(k),
                        k + 1 < steps,
                        metal_input_.buffer,
                        metal_input_.offset,
                        metal_position_.buffer,
                        metal_position_.offset,
                        static_cast<int32_t>(k + 2),
                        metal_mask_.buffer,
                        metal_mask_.offset,
                        static_cast<int32_t>(config.num_codebooks))) {
                    detail::metal_fast_sampler_wait(metal_sampler_.get());
                    ggml_backend_synchronize(backend);
                    throw std::runtime_error("Fish Audio Metal fast sampler enqueue failed");
                }
            }
            codes.resize(static_cast<size_t>(steps));
            const bool finished = detail::metal_fast_sampler_finish(
                metal_sampler_.get(), static_cast<int32_t>(steps), codes.data());
            ggml_backend_synchronize(backend);
            profile.fast_graph_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            if (!finished) {
                throw std::runtime_error("Fish Audio Metal fast sampler failed");
            }
        }
#endif

#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
        bool has_device_sampler() const noexcept { return hip_sampler_ != nullptr; }

        detail::HipFastTopKResult run_topk_code(
            int32_t code,
            int64_t position,
            int top_k,
            FishARProfile & profile) {
            const auto & config = runtime_->assets().config.fast;
            if (hip_sampler_ == nullptr || code < 0 || code >= config.vocab_size) {
                throw std::runtime_error("HIP Fish fast AR embedding gather is unavailable or code is invalid");
            }
            ++profile.fast_runs;
            auto timing_start = Clock::now();
            detail::hip_fast_sampler_prepare_step(
                hip_sampler_,
                static_cast<int32_t>(position),
                static_cast<int32_t>(config.num_codebooks),
                static_cast<int32_t *>(position_->data),
                mask_->data,
                core::backend_cuda_stream(runtime_->backend()));
            profile.fast_mask_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            detail::hip_fast_sampler_gather_embedding(
                hip_sampler_,
                code,
                static_cast<float *>(input_->data),
                core::backend_cuda_stream(runtime_->backend()));
            profile.fast_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            // Graph, top-k and the result copy queued on one stream; one wait.
            timing_start = Clock::now();
            void * stream = core::backend_cuda_stream(runtime_->backend());
            const ggml_status status = core::compute_backend_graph_async(runtime_->backend(), graph_, "fish_audio.ar.fast");
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Fish Audio fast AR graph compute failed");
            }
            detail::hip_fast_sampler_topk_on_stream(
                hip_sampler_, static_cast<const float *>(logits_->data), top_k, stream);
            const detail::HipFastTopKResult * pinned = detail::hip_fast_sampler_wait(hip_sampler_, stream);
            profile.fast_graph_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            detail::HipFastTopKResult result;
            result.count = pinned->count;
            result.max_logit = pinned->max_logit;
            result.denom = pinned->denom;
            std::copy_n(pinned->logits, pinned->count, result.logits);
            std::copy_n(pinned->indices, pinned->count, result.indices);
            profile.fast_output_read_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            return result;
        }

#endif

    private:
        std::shared_ptr<const FishDualARWeightsRuntime> runtime_;
        std::unique_ptr<ggml_context, GgmlContextDeleter> state_ctx_;
        std::unique_ptr<ggml_context, GgmlContextDeleter> graph_ctx_;
        ggml_tensor * input_ = nullptr;
        ggml_tensor * position_ = nullptr;
        ggml_tensor * mask_ = nullptr;
        ggml_tensor * logits_ = nullptr;
        std::vector<ggml_fp16_t> mask_scratch_;
        ggml_cgraph * graph_ = nullptr;
        ggml_cgraph * init_graph_ = nullptr;
        ggml_backend_buffer_ptr state_buffer_;
        ggml_gallocr_ptr gallocr_;
        ggml_gallocr_ptr init_gallocr_;
        ggml_tensor * pair_logits_ = nullptr;
        ggml_tensor * pair_input_ = nullptr;
        ggml_tensor * pair_positions_ = nullptr;
        ggml_tensor * pair_mask_ = nullptr;
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
        void * hip_sampler_ = nullptr;
#endif
#if defined(ENGINE_HAS_METAL_FISH_FAST_SAMPLER)
        std::unique_ptr<void, MetalFastSamplerDeleter> metal_sampler_;
        MetalTensorBufferView metal_logits_;
        MetalTensorBufferView metal_pair_logits_;
        MetalTensorBufferView metal_input_;
        MetalTensorBufferView metal_position_;
        MetalTensorBufferView metal_mask_;
#endif

        struct ReleaseGuard {
            explicit ReleaseGuard(FastGraph * graph) noexcept : graph_(graph) {}
            ~ReleaseGuard() {
                if (graph_ != nullptr) {
                    graph_->release_resources();
                }
            }
            void dismiss() noexcept { graph_ = nullptr; }

            FastGraph * graph_ = nullptr;
        };

        void release_resources() noexcept {
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
            if (hip_sampler_ != nullptr) {
                detail::hip_fast_sampler_destroy(hip_sampler_);
                hip_sampler_ = nullptr;
            }
#endif
#if defined(ENGINE_HAS_METAL_FISH_FAST_SAMPLER)
            metal_sampler_.reset();
#endif
            core::release_backend_graph_resources(runtime_->backend(), graph_);
            core::release_backend_graph_resources(runtime_->backend(), init_graph_);
            init_gallocr_.reset();
            gallocr_.reset();
            state_buffer_.reset();
        }
    };


#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
    struct FishFastSamplerDeleter {
        void operator()(void * workspace) const noexcept { detail::hip_fast_sampler_destroy(workspace); }
    };

    // Native batching (generate_batch): the slow-AR step over `batch` sequences, one KV lane each
    // ([batch, capacity, heads, head_dim] caches), per-lane positions and cache slots, and a [batch, 1, 1, steps]
    // mask whose rows each lane opens as it fills them. The graph attends over the first `steps` rows of every
    // lane (the batch's longest prompt plus its max_new_tokens) and projects onto the semantic lm_head rows only.
    class BatchStepGraph {
    public:
        struct Output {
            std::vector<float> logits;  // [batch, lm_rows]
            std::vector<float> hidden;  // [batch, dim]
        };

        BatchStepGraph(std::shared_ptr<const FishDualARWeightsRuntime> runtime, int64_t batch, int64_t capacity)
            : runtime_(std::move(runtime)),
              batch_(batch),
              capacity_(capacity) {
            ggml_init_params state_params{8ull * 1024ull * 1024ull, nullptr, true};
            state_ctx_.reset(ggml_init(state_params));
            if (state_ctx_ == nullptr) {
                throw std::runtime_error("failed to initialize Fish Audio batched AR step state context");
            }
            const auto & config = runtime_->assets().config.text;
            input_ = ggml_new_tensor_3d(state_ctx_.get(), GGML_TYPE_F32, config.dim, 1, batch_);
            positions_ = ggml_new_tensor_1d(state_ctx_.get(), GGML_TYPE_I32, batch_);
            slots_ = ggml_new_tensor_1d(state_ctx_.get(), GGML_TYPE_I32, batch_);
            const ggml_type cache_type = fish_kv_cache_type(runtime_->backend_type());
            const auto shape = core::TensorShape::from_dims({batch_, capacity_, config.n_local_heads, config.head_dim});
            std::vector<core::TensorValue> keys;
            std::vector<core::TensorValue> values;
            for (size_t layer = 0; layer < runtime_->weights().slow_layers.size(); ++layer) {
                for (auto * list : {&keys, &values}) {
                    list->push_back(core::wrap_tensor(
                        ggml_new_tensor_4d(
                            state_ctx_.get(), cache_type, config.head_dim, config.n_local_heads, capacity_, batch_),
                        shape,
                        cache_type));
                }
            }
            state_buffer_.reset(ggml_backend_alloc_ctx_tensors(state_ctx_.get(), runtime_->backend()));
            if (state_buffer_ == nullptr) {
                throw std::runtime_error("failed to allocate Fish Audio batched AR step state tensors");
            }
            // Masked rows still reach the kernels: start from zeros, never from uninitialised memory.
            ggml_backend_buffer_clear(state_buffer_.get(), 0);
            runtime::TransformerKVCacheOptions cache_options;
            cache_options.lazy_import_scratch = true;
            cache_options.allow_bf16_storage = cache_type == GGML_TYPE_BF16;
            cache_options.allow_f16_storage = cache_type == GGML_TYPE_F16;
            cache_ = runtime::TransformerBatchedKVCache(
                capacity_, batch_, config.n_local_heads * config.head_dim, std::move(keys), std::move(values),
                cache_options);
            std::tie(lm_row_begin_, lm_rows_) = semantic_lm_rows(runtime_->assets().config);
            positions_host_.assign(static_cast<size_t>(batch_), 0);
            slots_host_.assign(static_cast<size_t>(batch_), 0);
            gallocr_.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(runtime_->backend())));
            prepare_attention(capacity_);
        }

        // The buffers, the allocator and the contexts are owned members, so a constructor that throws part-way
        // frees what it had allocated; only the captured graph's backend resources need releasing here.
        ~BatchStepGraph() {
            core::release_backend_graph_resources(runtime_->backend(), graph_, true);
        }

        BatchStepGraph(const BatchStepGraph &) = delete;
        BatchStepGraph & operator=(const BatchStepGraph &) = delete;

        int64_t batch() const noexcept { return batch_; }
        int64_t capacity() const noexcept { return capacity_; }
        int64_t attention_steps() const noexcept { return attention_steps_; }
        int64_t lm_row_begin() const noexcept { return lm_row_begin_; }
        int64_t lm_rows() const noexcept { return lm_rows_; }

        FishPrefillCacheTarget prefill_target_cache(int64_t lane) const {
            FishPrefillCacheTarget out;
            for (size_t layer = 0; layer < runtime_->weights().slow_layers.size(); ++layer) {
                out.keys.push_back(cache_.key_tensor(layer));
                out.values.push_back(cache_.value_tensor(layer));
            }
            out.lane = lane;
            return out;
        }

        // Empties every lane before a new batch.
        void reset() { cache_.clear_on_backend(); }

        // steps[lane]: the prompt rows prefilled into that lane (0 for a lane without a sequence, which keeps row 0
        // visible so its attention stays finite).
        void finish_prefill(const std::vector<int64_t> & steps) {
            cache_.advance_after_direct_append(steps);
            const auto visible = ggml_fp32_to_fp16(0.0F);
            std::fill(mask_scratch_.begin(), mask_scratch_.end(), ggml_fp32_to_fp16(-INFINITY));
            for (int64_t lane = 0; lane < batch_; ++lane) {
                const int64_t rows = std::max<int64_t>(1, steps[static_cast<size_t>(lane)]);
                std::fill_n(mask_scratch_.begin() + lane * attention_steps_, rows, visible);
            }
            ggml_backend_tensor_set(mask_, mask_scratch_.data(), 0, mask_scratch_.size() * sizeof(ggml_fp16_t));
        }

        // One step for every lane. inputs: [batch, dim] embeddings; an inactive lane's input and outputs are
        // ignored, and its cache does not advance.
        void run(const std::vector<float> & inputs, const std::vector<bool> & active, FishARProfile & profile,
                 Output & out) {
            const auto & config = runtime_->assets().config.text;
            if (static_cast<int64_t>(inputs.size()) != batch_ * config.dim ||
                static_cast<int64_t>(active.size()) != batch_) {
                throw std::runtime_error("Fish Audio batched step input size mismatch");
            }
            ggml_backend_t backend = runtime_->backend();
            ++profile.step_runs;
            auto timing_start = Clock::now();
            const auto & valid = cache_.valid_steps_by_batch();
            const auto & ends = cache_.current_end_by_batch();
            const auto visible = ggml_fp32_to_fp16(0.0F);
            std::vector<int64_t> advance(static_cast<size_t>(batch_), 0);
            for (int64_t lane = 0; lane < batch_; ++lane) {
                const auto i = static_cast<size_t>(lane);
                if (active[i] && valid[i] >= attention_steps_) {
                    throw std::runtime_error("Fish Audio batched step cache exceeds capacity");
                }
                const int64_t row = std::min(valid[i], attention_steps_ - 1);
                positions_host_[i] = static_cast<int32_t>(ends[i]);
                slots_host_[i] = static_cast<int32_t>(lane * capacity_ + row);
                if (active[i]) {
                    const size_t at = static_cast<size_t>(lane * attention_steps_ + row);
                    mask_scratch_[at] = visible;
                    ggml_backend_tensor_set_async(backend, mask_, &mask_scratch_[at], at * sizeof(ggml_fp16_t),
                                                  sizeof(ggml_fp16_t));
                    advance[i] = 1;
                }
            }
            ggml_backend_tensor_set_async(backend, positions_, positions_host_.data(), 0,
                                          positions_host_.size() * sizeof(int32_t));
            ggml_backend_tensor_set_async(backend, slots_, slots_host_.data(), 0, slots_host_.size() * sizeof(int32_t));
            profile.step_mask_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            ggml_backend_tensor_set_async(backend, input_, inputs.data(), 0, inputs.size() * sizeof(float));
            profile.step_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            const ggml_status status = core::compute_backend_graph(backend, graph_, nullptr, "fish_audio.ar.batch_step");
            profile.step_graph_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Fish Audio batched AR step graph compute failed");
            }
            cache_.advance_after_direct_append(advance);
            timing_start = Clock::now();
            out.logits.resize(static_cast<size_t>(batch_ * lm_rows_));
            out.hidden.resize(static_cast<size_t>(batch_ * config.dim));
            ggml_backend_tensor_get(logits_, out.logits.data(), 0, out.logits.size() * sizeof(float));
            ggml_backend_tensor_get(hidden_, out.hidden.data(), 0, out.hidden.size() * sizeof(float));
            profile.step_output_read_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
        }

        void prepare_attention(int64_t steps) {
            if (steps <= 0 || steps > capacity_) {
                throw std::runtime_error("Fish Audio batched step attention extent is out of range");
            }
            core::release_backend_graph_resources(runtime_->backend(), graph_, true);
            graph_ = nullptr;
            attention_steps_ = 0;
            graph_ctx_.reset();
            mask_buffer_.reset();
            // The mask has its own small buffer, sized for this extent; the KV state keeps its capacity.
            mask_ctx_.reset(ggml_init({ggml_tensor_overhead() * 2, nullptr, true}));
            if (mask_ctx_ == nullptr) {
                throw std::runtime_error("failed to initialize Fish Audio batched AR mask context");
            }
            mask_ = ggml_new_tensor_4d(mask_ctx_.get(), GGML_TYPE_F16, steps, 1, 1, batch_);
            mask_buffer_.reset(ggml_backend_alloc_ctx_tensors(mask_ctx_.get(), runtime_->backend()));
            if (mask_buffer_ == nullptr) {
                throw std::runtime_error("failed to allocate Fish Audio batched AR mask");
            }
            ggml_init_params graph_params{runtime_->graph_arena_bytes(), nullptr, true};
            graph_ctx_.reset(ggml_init(graph_params));
            if (graph_ctx_ == nullptr) {
                throw std::runtime_error("failed to initialize Fish Audio batched AR step context");
            }
            const auto & assets = runtime_->assets();
            const auto & config = assets.config.text;
            core::ModuleBuildContext ctx{graph_ctx_.get(), "fish_audio.ar.batch_step", runtime_->backend_type()};
            auto input = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({batch_, 1, config.dim}));
            input = core::wrap_tensor(ggml_cpy(ctx.ggml, input_, input.tensor), input.shape, input.type);
            auto * graph = ggml_new_graph_custom(graph_ctx_.get(), 65536, false);
            auto & constants = runtime_->slow_step_constants();
            constants.begin_graph();
            auto decoder = build_fish_static_decoder_batched(
                ctx,
                graph,
                input,
                core::wrap_tensor(positions_, core::TensorShape::from_dims({batch_}), GGML_TYPE_I32),
                bind_slow_weights(constants, runtime_->weights(), config),
                make_slow_decoder_config(config, runtime_->backend_type()),
                core::wrap_tensor(mask_, core::TensorShape::from_dims({batch_, 1, 1, steps}), GGML_TYPE_F16),
                core::wrap_tensor(slots_, core::TensorShape::from_dims({batch_}), GGML_TYPE_I32),
                cache_,
                assets.config.norm_fastlayer_input,
                lm_row_begin_,
                lm_rows_);
            ggml_set_output(decoder.hidden.tensor);
            ggml_set_output(decoder.logits.tensor);
            ggml_build_forward_expand(graph, decoder.logits.tensor);
            ggml_build_forward_expand(graph, decoder.hidden.tensor);
            constants.finish_graph();
            constants.ensure_uploaded();
            if (gallocr_ == nullptr ||
                !ggml_gallocr_reserve(gallocr_.get(), graph) ||
                !ggml_gallocr_alloc_graph(gallocr_.get(), graph)) {
                throw std::runtime_error("failed to allocate Fish Audio batched AR step tensors");
            }
            graph_ = graph;
            hidden_ = decoder.hidden.tensor;
            logits_ = decoder.logits.tensor;
            attention_steps_ = steps;
            mask_scratch_.assign(static_cast<size_t>(steps * batch_), ggml_fp32_to_fp16(-INFINITY));
        }

    private:
        std::shared_ptr<const FishDualARWeightsRuntime> runtime_;
        int64_t batch_ = 0;
        int64_t capacity_ = 0;
        int64_t attention_steps_ = 0;
        int64_t lm_row_begin_ = 0;
        int64_t lm_rows_ = 0;
        std::unique_ptr<ggml_context, GgmlContextDeleter> state_ctx_;
        std::unique_ptr<ggml_context, GgmlContextDeleter> mask_ctx_;
        std::unique_ptr<ggml_context, GgmlContextDeleter> graph_ctx_;
        ggml_tensor * input_ = nullptr;
        ggml_tensor * positions_ = nullptr;
        ggml_tensor * slots_ = nullptr;
        ggml_tensor * mask_ = nullptr;
        ggml_tensor * hidden_ = nullptr;
        ggml_tensor * logits_ = nullptr;
        ggml_cgraph * graph_ = nullptr;
        runtime::TransformerBatchedKVCache cache_;
        std::vector<int32_t> positions_host_;
        std::vector<int32_t> slots_host_;
        std::vector<ggml_fp16_t> mask_scratch_;
        ggml_backend_buffer_ptr state_buffer_;
        ggml_backend_buffer_ptr mask_buffer_;
        ggml_gallocr_ptr gallocr_;
    };

    // The fast AR over `batch` lanes, all at the same codebook position (one shared RoPE position, per-lane cache
    // slots and mask rows), with the device sampler extended to B rows: the mask, slot and position update, the
    // embedding gather and an exact top-k per row run on the device; each lane's draw stays on the host.
    class BatchFastGraph {
    public:
        BatchFastGraph(std::shared_ptr<const FishDualARWeightsRuntime> runtime, int64_t batch)
            : runtime_(std::move(runtime)),
              batch_(batch) {
            ggml_init_params state_params{8ull * 1024ull * 1024ull, nullptr, true};
            state_ctx_.reset(ggml_init(state_params));
            ggml_init_params graph_params{runtime_->graph_arena_bytes(), nullptr, true};
            graph_ctx_.reset(ggml_init(graph_params));
            if (state_ctx_ == nullptr || graph_ctx_ == nullptr) {
                throw std::runtime_error("failed to initialize Fish Audio batched fast AR contexts");
            }
            const auto & config = runtime_->assets().config.fast;
            const auto & weights = runtime_->weights();
            const int64_t codebooks = config.num_codebooks;
            input_ = ggml_new_tensor_3d(state_ctx_.get(), GGML_TYPE_F32, config.dim, 1, batch_);
            position_ = ggml_new_tensor_1d(state_ctx_.get(), GGML_TYPE_I32, 1);
            slots_ = ggml_new_tensor_1d(state_ctx_.get(), GGML_TYPE_I32, batch_);
            mask_ = ggml_new_tensor_4d(state_ctx_.get(), GGML_TYPE_F16, codebooks, 1, 1, batch_);
            const ggml_type cache_type = fish_kv_cache_type(runtime_->backend_type());
            const auto shape = core::TensorShape::from_dims({batch_, codebooks, config.n_local_heads, config.head_dim});
            std::vector<core::TensorValue> keys;
            std::vector<core::TensorValue> values;
            for (size_t layer = 0; layer < weights.fast_layers.size(); ++layer) {
                for (auto * list : {&keys, &values}) {
                    list->push_back(core::wrap_tensor(
                        ggml_new_tensor_4d(
                            state_ctx_.get(), cache_type, config.head_dim, config.n_local_heads, codebooks, batch_),
                        shape,
                        cache_type));
                }
            }
            state_buffer_.reset(ggml_backend_alloc_ctx_tensors(state_ctx_.get(), runtime_->backend()));
            if (state_buffer_ == nullptr) {
                throw std::runtime_error("failed to allocate Fish Audio batched fast AR state tensors");
            }
            ggml_backend_buffer_clear(state_buffer_.get(), 0);
            runtime::TransformerKVCacheOptions cache_options;
            cache_options.lazy_import_scratch = true;
            cache_options.allow_bf16_storage = cache_type == GGML_TYPE_BF16;
            cache_options.allow_f16_storage = cache_type == GGML_TYPE_F16;
            cache_ = runtime::TransformerBatchedKVCache(
                codebooks, batch_, config.n_local_heads * config.head_dim, std::move(keys), std::move(values),
                cache_options);

            core::ModuleBuildContext ctx{graph_ctx_.get(), "fish_audio.ar.batch_fast", runtime_->backend_type()};
            auto input = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({batch_, 1, config.dim}));
            input = core::wrap_tensor(ggml_cpy(ctx.ggml, input_, input.tensor), input.shape, input.type);
            graph_ = ggml_new_graph_custom(graph_ctx_.get(), 32768, false);
            auto & constants = runtime_->fast_constants();
            constants.begin_graph();
            modules::CausalDecoderWeights decoder_weights;
            decoder_weights.stack.layers.reserve(weights.fast_layers.size());
            for (const auto & layer : weights.fast_layers) {
                decoder_weights.stack.layers.push_back(bind_fast_layer(constants, layer, config));
            }
            decoder_weights.final_norm = binding::norm_data(constants, weights.fast_norm);
            decoder_weights.lm_head = binding::linear_data(constants, weights.fast_output);
            auto decoder = build_fish_static_decoder_batched(
                ctx,
                graph_,
                input,
                core::wrap_tensor(position_, core::TensorShape::from_dims({1}), GGML_TYPE_I32),
                decoder_weights,
                make_fast_decoder_config(config, runtime_->backend_type()),
                core::wrap_tensor(mask_, core::TensorShape::from_dims({batch_, 1, 1, codebooks}), GGML_TYPE_F16),
                core::wrap_tensor(slots_, core::TensorShape::from_dims({batch_}), GGML_TYPE_I32),
                cache_,
                true);
            logits_ = decoder.logits.tensor;
            ggml_set_output(logits_);
            ggml_build_forward_expand(graph_, logits_);
            constants.finish_graph();
            constants.ensure_uploaded();
            gallocr_.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(runtime_->backend())));
            if (gallocr_ == nullptr ||
                !ggml_gallocr_reserve(gallocr_.get(), graph_) ||
                !ggml_gallocr_alloc_graph(gallocr_.get(), graph_)) {
                throw std::runtime_error("failed to allocate Fish Audio batched fast AR graph");
            }
            sampler_.reset(
                detail::hip_fast_sampler_create(static_cast<int32_t>(config.vocab_size), static_cast<int32_t>(batch_)));
            upload_fast_embeddings(sampler_.get(), *runtime_);
        }

        // Owned members free the buffer, the allocator, the sampler and the contexts, also when the constructor
        // throws part-way.
        ~BatchFastGraph() {
            core::release_backend_graph_resources(runtime_->backend(), graph_);
        }

        BatchFastGraph(const BatchFastGraph &) = delete;
        BatchFastGraph & operator=(const BatchFastGraph &) = delete;

        int64_t batch() const noexcept { return batch_; }

        // Codebook 0: every lane's slow hidden state ([batch, dim]) in, nothing read back.
        void run_initial_step(const std::vector<float> & inputs, FishARProfile & profile) {
            const auto & config = runtime_->assets().config.fast;
            if (static_cast<int64_t>(inputs.size()) != batch_ * config.dim) {
                throw std::runtime_error("Fish Audio batched fast AR input size mismatch");
            }
            ++profile.fast_runs;
            void * stream = core::backend_cuda_stream(runtime_->backend());
            auto timing_start = Clock::now();
            prepare(0, stream);
            profile.fast_mask_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            ggml_backend_tensor_set_async(runtime_->backend(), input_, inputs.data(), 0, inputs.size() * sizeof(float));
            profile.fast_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            const ggml_status status = core::compute_backend_graph_async(runtime_->backend(), graph_, "fish_audio.ar.batch_fast");
            profile.fast_graph_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Fish Audio batched fast AR graph compute failed");
            }
        }

        // Codebook `position`: gathers each lane's previous code, runs the graph and an exact top-k of `top_k` per
        // lane, and returns one result per lane (valid until the next call).
        const std::vector<detail::HipFastTopKResult> & run_topk_codes(
            const std::vector<int32_t> & codes, int64_t position, int top_k, FishARProfile & profile) {
            if (static_cast<int64_t>(codes.size()) != batch_) {
                throw std::runtime_error("Fish Audio batched fast AR code count mismatch");
            }
            ++profile.fast_runs;
            void * stream = core::backend_cuda_stream(runtime_->backend());
            auto timing_start = Clock::now();
            prepare(position, stream);
            profile.fast_mask_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            detail::hip_fast_sampler_gather_embeddings(
                sampler_.get(), codes.data(), static_cast<int32_t>(batch_), static_cast<float *>(input_->data), stream);
            profile.fast_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            // Graph, top-k and the result copy queued on one stream; one wait.
            timing_start = Clock::now();
            const ggml_status status = core::compute_backend_graph_async(runtime_->backend(), graph_, "fish_audio.ar.batch_fast");
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Fish Audio batched fast AR graph compute failed");
            }
            detail::hip_fast_sampler_topk_rows_on_stream(
                sampler_.get(), static_cast<const float *>(logits_->data), static_cast<int32_t>(batch_), top_k, stream);
            const detail::HipFastTopKResult * pinned = detail::hip_fast_sampler_wait(sampler_.get(), stream);
            profile.fast_graph_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            results_.assign(pinned, pinned + batch_);
            profile.fast_output_read_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            return results_;
        }

    private:
        void prepare(int64_t position, void * stream) {
            detail::hip_fast_sampler_prepare_step_rows(
                sampler_.get(),
                static_cast<int32_t>(position),
                static_cast<int32_t>(runtime_->assets().config.fast.num_codebooks),
                static_cast<int32_t>(batch_),
                static_cast<int32_t *>(position_->data),
                mask_->data,
                static_cast<int32_t *>(slots_->data),
                stream);
        }

        std::shared_ptr<const FishDualARWeightsRuntime> runtime_;
        int64_t batch_ = 0;
        std::unique_ptr<ggml_context, GgmlContextDeleter> state_ctx_;
        std::unique_ptr<ggml_context, GgmlContextDeleter> graph_ctx_;
        ggml_tensor * input_ = nullptr;
        ggml_tensor * position_ = nullptr;
        ggml_tensor * slots_ = nullptr;
        ggml_tensor * mask_ = nullptr;
        ggml_tensor * logits_ = nullptr;
        ggml_cgraph * graph_ = nullptr;
        runtime::TransformerBatchedKVCache cache_;
        ggml_backend_buffer_ptr state_buffer_;
        ggml_gallocr_ptr gallocr_;
        std::unique_ptr<void, FishFastSamplerDeleter> sampler_;
        std::vector<detail::HipFastTopKResult> results_;
    };

    struct BatchLane {
        SampleState sample;
        std::vector<int32_t> frame;      // the frame sampled last: main token, then one code per codebook
        std::vector<int32_t> generated;  // frame-major codes kept so far
        int64_t frames = 0;              // frames sampled, the last one included
        bool active = false;
    };

    void ensure_batch_graphs(int64_t batch, int64_t capacity, FishARProfile & profile) {
        if (!batch_fast_graph_ || batch_fast_graph_->batch() != batch) {
            const auto build_start = Clock::now();
            batch_fast_graph_.reset();
            batch_fast_graph_ = std::make_unique<BatchFastGraph>(runtime_, batch);
            profile.graph_build_fast_ms += engine::debug::elapsed_ms(build_start, Clock::now());
        }
        if (!batch_step_graph_ || batch_step_graph_->batch() != batch || batch_step_graph_->capacity() < capacity) {
            const auto build_start = Clock::now();
            batch_step_graph_.reset();
            batch_step_graph_ = std::make_unique<BatchStepGraph>(runtime_, batch, capacity);
            profile.graph_build_step_ms += engine::debug::elapsed_ms(build_start, Clock::now());
        }
        if (batch_step_graph_->attention_steps() != capacity) {
            const auto build_start = Clock::now();
            batch_step_graph_->prepare_attention(capacity);
            profile.graph_build_step_ms += engine::debug::elapsed_ms(build_start, Clock::now());
        }
    }

    // One frame for every active lane: each lane's main token on the host (its own SampleState), then the fast AR
    // for all lanes in lockstep, each lane drawing its codes from its own top-k on the host.
    void sample_frames_batch(
        const std::vector<std::vector<float>> & slow_logits,
        const std::vector<float> & slow_hidden,
        const std::vector<FishAudioGenerationOptions> & options,
        std::vector<BatchLane> & lanes,
        bool apply_ras,
        FishARProfile & profile) {
        const auto & config = runtime_->assets().config;
        auto & fast = *batch_fast_graph_;
        const int64_t codebooks = config.fast.num_codebooks;
        std::vector<int32_t> codes(static_cast<size_t>(fast.batch()), 0);
        std::vector<size_t> fast_lanes;
        int top_k = 0;
        for (size_t lane = 0; lane < lanes.size(); ++lane) {
            auto & state = lanes[lane];
            if (!state.active) {
                continue;
            }
            state.frame.assign(static_cast<size_t>(codebooks + 1), 0);
            const int32_t main_token = sample_main_token(slow_logits[lane], options[lane], state.sample, apply_ras, profile);
            state.frame[0] = main_token;
            if (!is_semantic_token(config, main_token)) {
                continue;
            }
            codes[lane] = std::clamp<int32_t>(
                main_token - static_cast<int32_t>(config.semantic_start_token_id),
                0,
                static_cast<int32_t>(config.fast.vocab_size - 1));
            state.frame[1] = codes[lane];
            top_k = std::max(top_k, options[lane].top_k);
            fast_lanes.push_back(lane);
        }
        if (fast_lanes.empty()) {
            return;
        }
        fast.run_initial_step(slow_hidden, profile);
        for (int64_t codebook = 1; codebook < codebooks; ++codebook) {
            // An exact top-k is a prefix of a larger one, so one top-k of the largest top_k serves every lane.
            const auto & results = fast.run_topk_codes(codes, codebook, top_k, profile);
            const auto timing_start = Clock::now();
            for (const size_t lane : fast_lanes) {
                auto result = results[lane];
                result.count = std::min(result.count, static_cast<int32_t>(options[lane].top_k));
                codes[lane] = sample_from_hip_topk(
                    result,
                    static_cast<size_t>(config.fast.vocab_size),
                    options[lane].temperature,
                    options[lane].top_p,
                    lanes[lane].sample,
                    sampling_policy_);
                lanes[lane].frame[static_cast<size_t>(codebook + 1)] = codes[lane];
            }
            profile.sample_fast_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
        }
    }
#endif

#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
    // The fast-AR embedding table, as F32 rows, into a device sampler workspace.
    static void upload_fast_embeddings(void * sampler, const FishDualARWeightsRuntime & runtime) {
        const auto & config = runtime.assets().config.fast;
        std::vector<float> embedding_table(static_cast<size_t>(config.vocab_size * config.dim));
        for (int64_t row = 0; row < config.vocab_size; ++row) {
            copy_tensor_row_to_f32(
                runtime.weights().fast_embedding_host,
                row,
                config.dim,
                embedding_table.data() + static_cast<size_t>(row * config.dim));
        }
        detail::hip_fast_sampler_upload_embeddings(
            sampler,
            embedding_table.data(),
            static_cast<int32_t>(config.vocab_size),
            static_cast<int32_t>(config.dim));
    }
#endif

    void ensure_prefill_graph(int64_t steps, FishARProfile & profile) {
        if (!prefill_graph_ || prefill_graph_->steps() != steps) {
            const auto build_start = Clock::now();
            if (!step_graph_) {
                throw std::runtime_error("Fish Audio AR prefill requires a step graph");
            }
            prefill_graph_ = std::make_unique<PrefillGraph>(runtime_, steps, step_graph_->prefill_target_cache());
            profile.graph_build_prefill_ms += engine::debug::elapsed_ms(build_start, Clock::now());
        }
    }

    void ensure_step_graph(int64_t cache_steps, FishARProfile & profile, bool semantic_head = false) {
        if (!step_graph_ || step_graph_->cache_steps() < cache_steps || step_graph_->semantic_head() != semantic_head) {
            const auto build_start = Clock::now();
            prefill_graph_.reset();
            step_graph_.reset();
            step_graph_ = std::make_unique<StepGraph>(runtime_, cache_steps, semantic_head);
            profile.graph_build_step_ms += engine::debug::elapsed_ms(build_start, Clock::now());
        } else if (step_graph_->attention_steps() != cache_steps) {
            const auto build_start = Clock::now();
            step_graph_->prepare_attention(cache_steps);
            profile.graph_build_step_ms += engine::debug::elapsed_ms(build_start, Clock::now());
        }
    }

    void ensure_fast_graph(FishARProfile & profile) {
        if (!fast_graph_) {
            const auto build_start = Clock::now();
            fast_graph_ = std::make_unique<FastGraph>(runtime_);
            profile.graph_build_fast_ms += engine::debug::elapsed_ms(build_start, Clock::now());
        }
    }

    // The slow step projects only onto the lm_head rows the sampler can pick:
    // on Metal always, and on HIP when the device fast sampler is active.
    bool semantic_head_enabled() const {
        if (runtime_->backend_type() == core::BackendType::Metal) {
            return true;
        }
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
        return fast_graph_ != nullptr && fast_graph_->has_device_sampler();
#else
        return false;
#endif
    }

    int32_t im_end_id() const {
        return static_cast<int32_t>(runtime_->assets().config.im_end_token_id);
    }

    // Frame-major generated codes ([frames, codebooks]) as codebook-major FishDacCodes.
    engine::codecs::FishDacCodes codes_from_frames(const std::vector<int32_t> & frame_major) const {
        engine::codecs::FishDacCodes out;
        out.codebooks = runtime_->assets().config.fast.num_codebooks;
        out.frames = static_cast<int64_t>(frame_major.size()) / out.codebooks;
        out.codes.assign(static_cast<size_t>(out.codebooks * out.frames), 0);
        for (int64_t frame_index = 0; frame_index < out.frames; ++frame_index) {
            for (int64_t codebook = 0; codebook < out.codebooks; ++codebook) {
                out.codes[static_cast<size_t>(codebook * out.frames + frame_index)] =
                    frame_major[static_cast<size_t>(frame_index * out.codebooks + codebook)];
            }
        }
        return out;
    }

    void append_frame(std::vector<int32_t> & out, const std::vector<int32_t> & frame) const {
        if (static_cast<int64_t>(frame.size()) != runtime_->assets().config.fast.num_codebooks + 1) {
            throw std::runtime_error("Fish Audio generated frame shape mismatch");
        }
        out.insert(out.end(), frame.begin() + 1, frame.end());
    }

    // The frame's semantic (main) token from the slow step's logits, with repetition-aware sampling: a semantic
    // token repeated within the last kRasWindow is replaced by a draw at the RAS high temperature and top-p.
    int32_t sample_main_token(
        const std::vector<float> & slow_logits,
        const FishAudioGenerationOptions & options,
        SampleState & sample,
        bool apply_ras,
        FishARProfile & profile) {
        const auto & config = runtime_->assets().config;
        const bool metal_sampling = runtime_->backend_type() == core::BackendType::Metal;
        auto timing_start = Clock::now();
        const auto biased = apply_semantic_bias(config, im_end_id(), slow_logits);
        profile.sample_bias_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
        timing_start = Clock::now();
        int32_t main_token = sample_from_logits(
            biased,
            options.temperature,
            options.top_p,
            options.top_k,
            sample,
            sampling_policy_,
            metal_sampling);
        profile.sample_main_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
        timing_start = Clock::now();
        const int32_t high_token = sample_from_logits(
            biased,
            kRasHighTemperature,
            kRasHighTopP,
            options.top_k,
            sample,
            sampling_policy_,
            metal_sampling);
        profile.sample_high_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
        if (apply_ras && is_semantic_token(config, main_token) &&
            std::find(sample.previous_main.begin(), sample.previous_main.end(), main_token) != sample.previous_main.end()) {
            main_token = high_token;
        }
        std::rotate(sample.previous_main.begin(), sample.previous_main.begin() + 1, sample.previous_main.end());
        sample.previous_main.back() = main_token;
        return main_token;
    }

    std::vector<int32_t> sample_frame(
        const std::vector<float> & slow_logits,
        const std::vector<float> & slow_hidden,
        const FishAudioGenerationOptions & options,
        SampleState & sample,
        bool apply_ras,
        FishARProfile & profile) {
        const auto & config = runtime_->assets().config;
        const auto & weights = runtime_->weights();
        const bool metal_sampling = runtime_->backend_type() == core::BackendType::Metal;
        const int32_t main_token = sample_main_token(slow_logits, options, sample, apply_ras, profile);
        auto timing_start = Clock::now();

        std::vector<int32_t> frame(static_cast<size_t>(config.fast.num_codebooks + 1), 0);
        frame[0] = main_token;
        if (!is_semantic_token(config, main_token)) {
            return frame;
        }
        int32_t code = std::clamp<int32_t>(
            main_token - static_cast<int32_t>(config.semantic_start_token_id),
            0,
            static_cast<int32_t>(config.fast.vocab_size - 1));
        frame[1] = code;
#if defined(ENGINE_HAS_METAL_FISH_FAST_SAMPLER)
        const int64_t metal_fast_steps = config.fast.num_codebooks - 1;
        const bool metal_sampler_path =
            fast_graph_->has_metal_sampler() && !sampling_policy_.cuda_fast_path &&
            options.top_k >= 1 && options.top_k <= detail::kMetalFastSamplerMaxTopK &&
            std::isfinite(options.temperature) && options.temperature > 0.0F &&
            std::isfinite(options.top_p) && options.top_p < 1.0F;
        if (metal_sampler_path) {
            timing_start = Clock::now();
            std::vector<double> uniforms(static_cast<size_t>(metal_fast_steps));
            for (int64_t k = 0; k < metal_fast_steps; ++k) {
                uniforms[static_cast<size_t>(k)] = sampling::mt19937_canonical_uniform(sample.rng);
            }
            sample.call_index += static_cast<uint64_t>(metal_fast_steps);
            profile.sample_fast_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            std::vector<int32_t> codes;
            fast_graph_->run_metal_frame(
                slow_hidden,
                code,
                options.top_k,
                options.temperature,
                options.top_p,
                uniforms,
                metal_fast_steps,
                codes,
                profile);
            std::copy(codes.begin(), codes.end(), frame.begin() + 2);
            return frame;
        }
#endif
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
        const bool hip_resident_fast_path =
            fast_graph_->has_device_sampler() &&
            options.top_k > 0 && options.top_k <= detail::kHipFastSamplerMaxTopK;
        const bool use_initial_step = hip_resident_fast_path || metal_sampling;
#else
        const bool use_initial_step = metal_sampling;
#endif
        const bool pair_step = fast_graph_->has_pair();
        if (!pair_step) {
            if (use_initial_step) {
                fast_graph_->run_initial_step(slow_hidden, profile);
            } else {
                (void) fast_graph_->run(slow_hidden, 0, profile);
            }
        }
        for (int64_t codebook = 1; codebook < config.fast.num_codebooks; ++codebook) {
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
            if (hip_resident_fast_path) {
                const auto topk = fast_graph_->run_topk_code(code, codebook, options.top_k, profile);
                timing_start = Clock::now();
                code = sample_from_hip_topk(
                    topk,
                    static_cast<size_t>(config.fast.vocab_size),
                    options.temperature,
                    options.top_p,
                    sample,
                    sampling_policy_);
                profile.sample_fast_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            } else
#endif
            {
                timing_start = Clock::now();
                const auto embedding = build_fast_embedding(config, weights, code);
                profile.fast_embedding_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
                const auto logits = pair_step && codebook == 1
                    ? fast_graph_->run_pair(slow_hidden, embedding, profile)
                    : fast_graph_->run(embedding, codebook, profile);
                timing_start = Clock::now();
                code = sample_from_logits(
                    logits,
                    options.temperature,
                    options.top_p,
                    options.top_k,
                    sample,
                    sampling_policy_,
                    metal_sampling);
                profile.sample_fast_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            }
            frame[static_cast<size_t>(codebook + 1)] = code;
        }
        return frame;
    }

    void log_profile(const FishARProfile & profile) const {
        engine::debug::timing_log_scalar("fish_audio.ar.profile.graph_build_prefill_ms", profile.graph_build_prefill_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.graph_build_step_ms", profile.graph_build_step_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.graph_build_fast_ms", profile.graph_build_fast_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.slow_embedding_ms", profile.slow_embedding_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.fast_embedding_ms", profile.fast_embedding_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.prefill_input_upload_ms", profile.prefill_input_upload_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.prefill_graph_ms", profile.prefill_graph_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.prefill_output_read_ms", profile.prefill_output_read_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.step_input_upload_ms", profile.step_input_upload_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.step_mask_upload_ms", profile.step_mask_upload_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.step_graph_ms", profile.step_graph_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.step_output_read_ms", profile.step_output_read_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.fast_input_upload_ms", profile.fast_input_upload_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.fast_mask_upload_ms", profile.fast_mask_upload_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.fast_graph_ms", profile.fast_graph_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.fast_output_read_ms", profile.fast_output_read_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.sample_bias_ms", profile.sample_bias_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.sample_main_ms", profile.sample_main_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.sample_high_ms", profile.sample_high_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.sample_fast_ms", profile.sample_fast_ms);
        engine::debug::trace_log_scalar("fish_audio.ar.profile.prefill_runs", profile.prefill_runs);
        engine::debug::trace_log_scalar("fish_audio.ar.profile.step_runs", profile.step_runs);
        engine::debug::trace_log_scalar("fish_audio.ar.profile.fast_runs", profile.fast_runs);
        engine::debug::trace_log_scalar("fish_audio.ar.profile.generated_frames", profile.generated_frames);
    }

    std::shared_ptr<const FishDualARWeightsRuntime> runtime_;
    sampling::TorchCudaSamplingPolicy sampling_policy_;
    std::unique_ptr<PrefillGraph> prefill_graph_;
    std::unique_ptr<StepGraph> step_graph_;
    std::unique_ptr<FastGraph> fast_graph_;
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
    std::unique_ptr<BatchStepGraph> batch_step_graph_;
    std::unique_ptr<BatchFastGraph> batch_fast_graph_;
#endif
};

FishAudioDualARRuntime::FishAudioDualARRuntime(
    std::shared_ptr<const FishAudioAssets> assets,
    core::BackendConfig backend,
    int threads,
    size_t graph_arena_bytes,
    size_t weight_context_bytes,
    assets::TensorStorageType weight_storage_type)
    : impl_(std::make_unique<Impl>(
          std::move(assets),
          backend,
          threads,
          graph_arena_bytes,
          weight_context_bytes,
          weight_storage_type)) {}

FishAudioDualARRuntime::~FishAudioDualARRuntime() = default;

engine::codecs::FishDacCodes FishAudioDualARRuntime::generate(
    const FishAudioPrompt & prompt,
    const FishAudioGenerationOptions & options,
    const std::function<void(const std::vector<int32_t> &)> & on_frame) {
    return impl_->generate(prompt, options, on_frame);
}

void FishAudioDualARRuntime::release_runtime_graphs() {
    impl_->release_runtime_graphs();
}

bool FishAudioDualARRuntime::supports_batch(const FishAudioGenerationOptions & options) const {
    return impl_->supports_batch(options);
}

std::vector<engine::codecs::FishDacCodes> FishAudioDualARRuntime::generate_batch(
    const std::vector<FishAudioPrompt> & prompts,
    const std::vector<FishAudioGenerationOptions> & options,
    const std::function<void(size_t, const engine::codecs::FishDacCodes &)> & on_done) {
    return impl_->generate_batch(prompts, options, on_done);
}

}  // namespace engine::models::fish_audio
