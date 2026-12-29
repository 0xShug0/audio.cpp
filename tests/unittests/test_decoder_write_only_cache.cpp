#include "engine/framework/core/backend.h"
#include "engine/framework/core/module.h"
#include "engine/framework/modules/transformers/decoder.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpp.h>
#include <ggml.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace core = engine::core;
using namespace engine::modules;

constexpr size_t kGraphBytes = 8 * 1024 * 1024;
constexpr size_t kGraphNodes = 2048;
constexpr size_t kExecutionGraphBytes = 16 * 1024 * 1024;
constexpr size_t kExecutionGraphNodes = 4096;
constexpr int64_t kHidden = 64;
constexpr int64_t kHeads = 4;
constexpr int64_t kKvHeads = 2;
constexpr int64_t kIntermediate = 32;
constexpr int64_t kCacheSteps = 4;
constexpr int64_t kStructuralHeadDim = 16;
// Metal flash attention only supports head dimensions >= 32; the execution test runs
// the full tail graph, so its head width must stay on the shared flash-attention list.
constexpr int64_t kExecutionHeadDim = 32;

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

int count_op(ggml_cgraph * graph, ggml_op op) {
    int count = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        count += node != nullptr && node->op == op ? 1 : 0;
    }
    return count;
}

core::TensorValue make_tensor(
    core::ModuleBuildContext & ctx,
    ggml_type type,
    std::initializer_list<int64_t> dims) {
    return core::make_tensor(ctx, type, core::TensorShape::from_dims(dims));
}

DecoderLayerConfig make_decoder_config(
    int64_t head_dim,
    DecoderStaticCacheUpdateMode update_mode) {
    DecoderLayerConfig config;
    config.hidden_size = kHidden;
    config.num_attention_heads = kHeads;
    config.num_key_value_heads = kKvHeads;
    config.head_dim = head_dim;
    config.intermediate_size = kIntermediate;
    config.rms_norm_eps = 1e-5f;
    config.rope_type = GGML_ROPE_TYPE_NORMAL;
    config.qkv_layout = DecoderQKVLayout::PackedQKV;
    config.use_qk_norm = true;
    config.position_encoding = DecoderPositionEncoding::Rotary;
    config.activation_cast.enabled = true;
    config.activation_cast.type = GGML_TYPE_BF16;
    config.activation_cast.fused_round = true;
    config.activation_cast.after_input_norm = true;
    config.activation_cast.after_qk_norm = true;
    config.activation_cast.after_rope = true;
    config.activation_cast.after_static_cache_update = false;
    config.activation_cast.after_attention = true;
    config.activation_cast.after_attention_output = true;
    config.activation_cast.after_residual = true;
    config.activation_cast.after_ffn_norm = true;
    config.activation_cast.after_mlp_projection = true;
    config.activation_cast.after_mlp_silu = true;
    config.activation_cast.after_mlp_mul = true;
    config.activation_cast.after_output = true;
    config.runtime.attention.prefill_mode = DecoderAttentionMode::FlashGroupedViewKV;
    config.runtime.attention.static_mode = DecoderAttentionMode::FlashGroupedViewKV;
    config.runtime.static_cache.update_mode = update_mode;
    config.runtime.static_cache.set_rows_mode = DecoderStaticCacheSetRowsMode::BackendViewOptimized;
    config.runtime.mlp.mode = DecoderMLPMode::PackedGateUp;
    return config;
}

DecoderLayerWeights make_decoder_weights(core::ModuleBuildContext & ctx, int64_t head_dim) {
    const int64_t q_out = kHeads * head_dim;
    const int64_t kv_out = kKvHeads * head_dim;
    DecoderLayerWeights weights;
    weights.input_norm = {make_tensor(ctx, GGML_TYPE_F32, {kHidden}), std::nullopt};
    weights.q_norm = {make_tensor(ctx, GGML_TYPE_F32, {head_dim}), std::nullopt};
    weights.k_norm = {make_tensor(ctx, GGML_TYPE_F32, {head_dim}), std::nullopt};
    weights.post_norm = {make_tensor(ctx, GGML_TYPE_F32, {kHidden}), std::nullopt};
    weights.self_attention.qkv_weight =
        make_tensor(ctx, GGML_TYPE_Q8_0, {q_out + 2 * kv_out, kHidden});
    weights.self_attention.out_weight = make_tensor(ctx, GGML_TYPE_F32, {kHidden, q_out});
    weights.mlp.gate_up_proj = LinearWeights{
        make_tensor(ctx, GGML_TYPE_F32, {kIntermediate * 2, kHidden}),
        std::nullopt,
    };
    weights.mlp.down_proj = {
        make_tensor(ctx, GGML_TYPE_F32, {kHidden, kIntermediate}),
        std::nullopt,
    };
    return weights;
}

struct LayerGraph {
    ggml_context * ggml = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * output = nullptr;
};

LayerGraph build_graph(
    core::BackendType backend_type,
    DecoderStaticCacheUpdateMode update_mode,
    bool write_only) {
    LayerGraph result;
    ggml_init_params params{kGraphBytes, nullptr, true};
    result.ggml = ggml_init(params);
    if (result.ggml == nullptr) {
        throw std::runtime_error("failed to initialize decoder graph test context");
    }
    core::ModuleBuildContext ctx{result.ggml, "decoder_write_only_cache_test", backend_type};

    const auto input = make_tensor(ctx, GGML_TYPE_F32, {1, 1, kHidden});
    const auto positions = make_tensor(ctx, GGML_TYPE_I32, {1});
    const auto cache_key = make_tensor(ctx, GGML_TYPE_F16, {1, kCacheSteps, kKvHeads, kStructuralHeadDim});
    const auto cache_value = make_tensor(ctx, GGML_TYPE_F16, {1, kCacheSteps, kKvHeads, kStructuralHeadDim});
    const auto cache_slot = make_tensor(ctx, GGML_TYPE_I64, {1});
    const auto attention_mask = make_tensor(ctx, GGML_TYPE_F16, {1, 1, 1, kCacheSteps});

    const auto weights = make_decoder_weights(ctx, kStructuralHeadDim);
    const auto config = make_decoder_config(kStructuralHeadDim, update_mode);

    result.graph = ggml_new_graph_custom(result.ggml, kGraphNodes, false);
    const DecoderLayerModule layer(config);
    if (write_only) {
        layer.build_with_static_cache_write_only(
            ctx, result.graph, input, positions, weights, cache_key, cache_value, cache_slot);
        return result;
    }
    const auto outputs = layer.build_with_static_cache_tail(
        ctx, result.graph, input, positions, weights, cache_key, cache_value, cache_slot, attention_mask);
    ggml_build_forward_expand(result.graph, outputs.output.tensor);
    result.output = outputs.output.tensor;
    return result;
}

LayerGraph build_block_pair_graph(
    core::BackendType backend_type,
    bool pair_lowering,
    DecoderQKVLayout qkv_layout,
    DecoderMLPMode mlp_mode) {
    LayerGraph result;
    ggml_init_params params{kGraphBytes, nullptr, true};
    result.ggml = ggml_init(params);
    if (result.ggml == nullptr) {
        throw std::runtime_error("failed to initialize decoder pair graph test context");
    }
    core::ModuleBuildContext ctx{result.ggml, "decoder_pair_lowering_test", backend_type};

    const int64_t q_out = kHeads * kStructuralHeadDim;
    const int64_t kv_out = kKvHeads * kStructuralHeadDim;
    const auto input = make_tensor(ctx, GGML_TYPE_F32, {1, 2, kHidden});
    const auto positions = make_tensor(ctx, GGML_TYPE_I32, {2});
    const auto cache_key = make_tensor(ctx, GGML_TYPE_F16, {1, kCacheSteps, kKvHeads, kStructuralHeadDim});
    const auto cache_value = make_tensor(ctx, GGML_TYPE_F16, {1, kCacheSteps, kKvHeads, kStructuralHeadDim});
    const auto cache_slot = make_tensor(ctx, GGML_TYPE_I32, {2});
    const auto attention_mask = make_tensor(ctx, GGML_TYPE_F16, {1, 1, 2, kCacheSteps});

    DecoderLayerWeights weights;
    weights.input_norm = {make_tensor(ctx, GGML_TYPE_F32, {kHidden}), std::nullopt};
    weights.q_norm = {make_tensor(ctx, GGML_TYPE_F32, {kStructuralHeadDim}), std::nullopt};
    weights.k_norm = {make_tensor(ctx, GGML_TYPE_F32, {kStructuralHeadDim}), std::nullopt};
    weights.post_norm = {make_tensor(ctx, GGML_TYPE_F32, {kHidden}), std::nullopt};
    if (qkv_layout == DecoderQKVLayout::PackedQKV) {
        weights.self_attention.qkv_weight =
            make_tensor(ctx, GGML_TYPE_Q8_0, {q_out + 2 * kv_out, kHidden});
    } else {
        weights.self_attention.q_weight = make_tensor(ctx, GGML_TYPE_Q8_0, {q_out, kHidden});
        weights.self_attention.k_weight = make_tensor(ctx, GGML_TYPE_Q8_0, {kv_out, kHidden});
        weights.self_attention.v_weight = make_tensor(ctx, GGML_TYPE_Q8_0, {kv_out, kHidden});
    }
    weights.self_attention.out_weight = make_tensor(ctx, GGML_TYPE_Q8_0, {kHidden, q_out});
    if (mlp_mode == DecoderMLPMode::PackedGateUp) {
        weights.mlp.gate_up_proj = LinearWeights{
            make_tensor(ctx, GGML_TYPE_Q8_0, {kIntermediate * 2, kHidden}),
            std::nullopt,
        };
    } else {
        weights.mlp.gate_proj = {
            make_tensor(ctx, GGML_TYPE_Q8_0, {kIntermediate, kHidden}),
            std::nullopt,
        };
        weights.mlp.up_proj = {
            make_tensor(ctx, GGML_TYPE_Q8_0, {kIntermediate, kHidden}),
            std::nullopt,
        };
    }
    weights.mlp.down_proj = {
        make_tensor(ctx, GGML_TYPE_Q8_0, {kHidden, kIntermediate}),
        std::nullopt,
    };

    auto config = make_decoder_config(kStructuralHeadDim, DecoderStaticCacheUpdateMode::DirectSetRows);
    config.qkv_layout = qkv_layout;
    config.runtime.mlp.mode = mlp_mode;
    config.runtime.projection.metal_q8_0_pair_lowering = pair_lowering;

    result.graph = ggml_new_graph_custom(result.ggml, kGraphNodes, false);
    const DecoderLayerModule layer(config);
    const auto outputs = layer.build_with_static_cache_block(
        ctx, result.graph, input, positions, weights, cache_key, cache_value, cache_slot, attention_mask);
    ggml_build_forward_expand(result.graph, outputs.output.tensor);
    result.output = outputs.output.tensor;
    return result;
}

void ensure_graph_has_only_projection_matmuls(
    ggml_cgraph * graph,
    bool pair_lowering,
    int expected_projections) {
    require(count_op(graph, GGML_OP_FLASH_ATTN_EXT) == 1,
        "block graph must keep its single flash-attention node");
    int projections = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        if (node == nullptr || node->op != GGML_OP_MUL_MAT) {
            continue;
        }
        ++projections;
        const int32_t expected = pair_lowering
            ? GGML_MUL_MAT_LOWERING_METAL_Q8_0_PAIR
            : GGML_MUL_MAT_LOWERING_DEFAULT;
        require(node->op_params[1] == expected,
            pair_lowering
                ? "enabled pair policy must tag every projection matmul"
                : "default pair policy must keep default projection lowering");
    }
    require(projections == expected_projections,
        pair_lowering
            ? "enabled pair policy must tag every expected projection"
            : "default block graph must keep its expected projection matmuls");
}

void test_metal_q8_0_pair_lowering_policy() {
    require(!DecoderProjectionPolicy{}.metal_q8_0_pair_lowering,
        "DecoderProjectionPolicy::metal_q8_0_pair_lowering must default to false");

    struct Case {
        DecoderQKVLayout qkv_layout;
        DecoderMLPMode mlp_mode;
        int expected_projections;
    };
    const Case cases[] = {
        {DecoderQKVLayout::PackedQKV, DecoderMLPMode::PackedGateUp, 4},
        {DecoderQKVLayout::Separate, DecoderMLPMode::Exact, 7},
    };
    for (const auto & test_case : cases) {
        for (const bool enabled : {false, true}) {
            const auto built = build_block_pair_graph(
                core::BackendType::Metal, enabled, test_case.qkv_layout, test_case.mlp_mode);
            ensure_graph_has_only_projection_matmuls(built.graph, enabled, test_case.expected_projections);
            ggml_free(built.ggml);
        }
    }
}

void test_write_only_builds_cache_updates_without_attention() {
    for (const auto backend : {core::BackendType::Metal, core::BackendType::Cpu}) {
        const auto write_only = build_graph(
            backend, DecoderStaticCacheUpdateMode::DirectSetRows, true);
        require(count_op(write_only.graph, GGML_OP_SET_ROWS) == 2,
            "write-only build must emit both static cache updates");
        require(count_op(write_only.graph, GGML_OP_FLASH_ATTN_EXT) == 0,
            "write-only build must skip attention");
        require(count_op(write_only.graph, GGML_OP_MUL_MAT) == 1,
            "write-only build must skip attention output and MLP projections");
        require(ggml_graph_n_nodes(write_only.graph) > 0,
            "write-only build must expand the cache update tensors");
        ggml_free(write_only.ggml);
    }
}

void test_write_only_scratch_tail_updates() {
    const auto write_only = build_graph(
        core::BackendType::Metal, DecoderStaticCacheUpdateMode::ScratchTail, true);
    require(count_op(write_only.graph, GGML_OP_CPY) == 2,
        "scratch-tail write-only build must copy K/V into the scratch slot");
    require(count_op(write_only.graph, GGML_OP_FLASH_ATTN_EXT) == 0,
        "scratch-tail write-only build must skip attention");
    require(count_op(write_only.graph, GGML_OP_MUL_MAT) == 1,
        "scratch-tail write-only build must skip the layer tail");
    ggml_free(write_only.ggml);
}

void test_default_static_cache_build_unchanged() {
    const auto layer = build_graph(
        core::BackendType::Metal, DecoderStaticCacheUpdateMode::DirectSetRows, false);
    require(layer.output != nullptr, "static-cache tail build must return a layer output");
    require(count_op(layer.graph, GGML_OP_FLASH_ATTN_EXT) == 1,
        "static-cache tail build must keep its attention node");
    require(count_op(layer.graph, GGML_OP_SET_ROWS) == 2,
        "static-cache tail build must keep both cache updates");
    require(count_op(layer.graph, GGML_OP_MUL_MAT) > 1,
        "static-cache tail build must keep attention output and MLP projections");
    ggml_free(layer.ggml);
}

struct BackendHandle {
    ggml_backend_t handle = nullptr;

    explicit BackendHandle(core::BackendType backend_type, int threads) {
        handle = core::init_backend({backend_type, 0, threads});
        if (handle == nullptr) {
            throw std::runtime_error("failed to initialize decoder cache test backend");
        }
    }

    ~BackendHandle() {
        if (handle != nullptr) {
            core::free_backend(handle);
        }
    }

    BackendHandle(const BackendHandle &) = delete;
    BackendHandle & operator=(const BackendHandle &) = delete;
};

bool backend_available(core::BackendType backend_type) {
    try {
        BackendHandle probe(backend_type, 1);
        return true;
    } catch (...) {
        return false;
    }
}

std::vector<float> patterned(size_t count, float phase, float scale) {
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) {
        const float x = static_cast<float>(i);
        values[i] = scale * (std::sin(phase + 0.19f * x) + 0.35f * std::cos(phase + 0.07f * x));
    }
    return values;
}

std::vector<float> norm_weights(size_t count, float phase, float scale) {
    auto values = patterned(count, phase, scale);
    for (float & value : values) {
        value += 1.0f;
    }
    return values;
}

std::vector<float> sentinel_values(size_t count, float phase) {
    auto values = patterned(count, phase, 0.5f);
    for (float & value : values) {
        value += 1.25f;
    }
    return values;
}

std::vector<uint8_t> encode_f16(const std::vector<float> & values) {
    std::vector<ggml_fp16_t> encoded(values.size());
    ggml_fp32_to_fp16_row(values.data(), encoded.data(), static_cast<int64_t>(values.size()));
    std::vector<uint8_t> bytes(encoded.size() * sizeof(ggml_fp16_t));
    std::memcpy(bytes.data(), encoded.data(), bytes.size());
    return bytes;
}

std::vector<uint8_t> encode_q8_0(
    const std::vector<float> & values,
    int64_t rows,
    int64_t columns) {
    require(values.size() == static_cast<size_t>(rows * columns), "Q8_0 fixture value count mismatch");
    const size_t expected =
        static_cast<size_t>(ggml_row_size(GGML_TYPE_Q8_0, columns)) * static_cast<size_t>(rows);
    std::vector<uint8_t> bytes(expected);
    const size_t written = ggml_quantize_chunk(
        GGML_TYPE_Q8_0, values.data(), bytes.data(), 0, rows, columns, nullptr);
    require(written == expected, "Q8_0 fixture quantization size mismatch");
    return bytes;
}

struct DeterministicFixture {
    std::vector<float> input;
    int32_t position = 0;
    std::vector<uint8_t> attention_mask;
    std::vector<uint8_t> initial_key;
    std::vector<uint8_t> initial_value;
    std::vector<float> input_norm;
    std::vector<float> q_norm;
    std::vector<float> k_norm;
    std::vector<float> post_norm;
    std::vector<uint8_t> qkv_q8_0;
    std::vector<float> out_weight;
    std::vector<float> gate_up;
    std::vector<float> down_proj;
};

DeterministicFixture make_fixture() {
    DeterministicFixture fixture;
    fixture.input = patterned(static_cast<size_t>(kHidden), 0.17f, 0.75f);
    fixture.position = 1;
    const std::vector<float> mask_values{
        0.0f, 0.0f, -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
    fixture.attention_mask = encode_f16(mask_values);
    const size_t cache_elements =
        static_cast<size_t>(kCacheSteps * kKvHeads * kExecutionHeadDim);
    fixture.initial_key = encode_f16(sentinel_values(cache_elements, 0.23f));
    fixture.initial_value = encode_f16(sentinel_values(cache_elements, 0.71f));
    fixture.input_norm = norm_weights(static_cast<size_t>(kHidden), 0.31f, 0.2f);
    fixture.q_norm = norm_weights(static_cast<size_t>(kExecutionHeadDim), 0.47f, 0.15f);
    fixture.k_norm = norm_weights(static_cast<size_t>(kExecutionHeadDim), 0.59f, 0.15f);
    fixture.post_norm = norm_weights(static_cast<size_t>(kHidden), 0.83f, 0.2f);
    const int64_t q_out = kHeads * kExecutionHeadDim;
    const int64_t kv_out = kKvHeads * kExecutionHeadDim;
    const int64_t qkv_out = q_out + 2 * kv_out;
    fixture.qkv_q8_0 = encode_q8_0(
        patterned(static_cast<size_t>(qkv_out * kHidden), 0.41f, 0.12f), qkv_out, kHidden);
    fixture.out_weight = patterned(static_cast<size_t>(kHidden * q_out), 1.1f, 0.08f);
    fixture.gate_up = patterned(static_cast<size_t>(2 * kIntermediate * kHidden), 1.7f, 0.10f);
    fixture.down_proj = patterned(static_cast<size_t>(kHidden * kIntermediate), 1.9f, 0.08f);
    return fixture;
}

struct ExecutionGraph {
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buffer;
    ggml_cgraph * graph = nullptr;
    core::TensorValue input;
    core::TensorValue positions;
    core::TensorValue cache_key;
    core::TensorValue cache_value;
    core::TensorValue cache_slot;
    core::TensorValue attention_mask;
    DecoderLayerWeights weights;
};

ExecutionGraph build_execution_graph(
    ggml_backend_t backend,
    core::BackendType backend_type,
    DecoderStaticCacheUpdateMode update_mode,
    bool write_only) {
    ExecutionGraph result;
    result.ctx.reset(ggml_init({kExecutionGraphBytes, nullptr, true}));
    require(result.ctx != nullptr, "failed to initialize decoder cache execution context");
    core::ModuleBuildContext ctx{result.ctx.get(), "decoder_write_only_cache_exec_test", backend_type};
    result.input = make_tensor(ctx, GGML_TYPE_F32, {1, 1, kHidden});
    result.positions = make_tensor(ctx, GGML_TYPE_I32, {1});
    result.cache_key = make_tensor(ctx, GGML_TYPE_F16, {1, kCacheSteps, kKvHeads, kExecutionHeadDim});
    result.cache_value = make_tensor(ctx, GGML_TYPE_F16, {1, kCacheSteps, kKvHeads, kExecutionHeadDim});
    result.cache_slot = make_tensor(ctx, GGML_TYPE_I32, {1});
    result.attention_mask = make_tensor(ctx, GGML_TYPE_F16, {1, 1, 1, kCacheSteps});
    result.weights = make_decoder_weights(ctx, kExecutionHeadDim);
    result.graph = ggml_new_graph_custom(result.ctx.get(), kExecutionGraphNodes, false);
    require(result.graph != nullptr, "failed to initialize decoder cache execution graph");
    const DecoderLayerModule layer(make_decoder_config(kExecutionHeadDim, update_mode));
    if (write_only) {
        layer.build_with_static_cache_write_only(
            ctx,
            result.graph,
            result.input,
            result.positions,
            result.weights,
            result.cache_key,
            result.cache_value,
            result.cache_slot);
    } else {
        const auto outputs = layer.build_with_static_cache_tail(
            ctx,
            result.graph,
            result.input,
            result.positions,
            result.weights,
            result.cache_key,
            result.cache_value,
            result.cache_slot,
            result.attention_mask);
        ggml_build_forward_expand(result.graph, outputs.output.tensor);
    }
    result.buffer.reset(ggml_backend_alloc_ctx_tensors(result.ctx.get(), backend));
    require(result.buffer != nullptr, "failed to allocate decoder cache execution tensors");
    return result;
}

void upload_fixture(ExecutionGraph & graph, const DeterministicFixture & fixture, int32_t cache_slot) {
    core::write_tensor_f32(graph.input, fixture.input);
    core::write_tensor_i32(graph.positions, {fixture.position});
    core::write_tensor_i32(graph.cache_slot, {cache_slot});
    require(fixture.attention_mask.size() == static_cast<size_t>(ggml_nbytes(graph.attention_mask.tensor)),
        "attention mask fixture size mismatch");
    require(fixture.initial_key.size() == static_cast<size_t>(ggml_nbytes(graph.cache_key.tensor)),
        "cache key fixture size mismatch");
    require(fixture.initial_value.size() == static_cast<size_t>(ggml_nbytes(graph.cache_value.tensor)),
        "cache value fixture size mismatch");
    require(fixture.qkv_q8_0.size() ==
            static_cast<size_t>(ggml_nbytes(graph.weights.self_attention.qkv_weight->tensor)),
        "Q8_0 QKV weight fixture size mismatch");
    ggml_backend_tensor_set(
        graph.attention_mask.tensor, fixture.attention_mask.data(), 0, fixture.attention_mask.size());
    ggml_backend_tensor_set(
        graph.cache_key.tensor, fixture.initial_key.data(), 0, fixture.initial_key.size());
    ggml_backend_tensor_set(
        graph.cache_value.tensor, fixture.initial_value.data(), 0, fixture.initial_value.size());
    core::write_tensor_f32(*graph.weights.input_norm.weight, fixture.input_norm);
    core::write_tensor_f32(*graph.weights.q_norm.weight, fixture.q_norm);
    core::write_tensor_f32(*graph.weights.k_norm.weight, fixture.k_norm);
    core::write_tensor_f32(*graph.weights.post_norm.weight, fixture.post_norm);
    ggml_backend_tensor_set(
        graph.weights.self_attention.qkv_weight->tensor,
        fixture.qkv_q8_0.data(),
        0,
        fixture.qkv_q8_0.size());
    core::write_tensor_f32(graph.weights.self_attention.out_weight, fixture.out_weight);
    core::write_tensor_f32(graph.weights.mlp.gate_up_proj->weight, fixture.gate_up);
    core::write_tensor_f32(graph.weights.mlp.down_proj.weight, fixture.down_proj);
}

struct CacheSnapshot {
    std::vector<uint8_t> key;
    std::vector<uint8_t> value;
};

CacheSnapshot run_cache_case(
    ggml_backend_t backend,
    core::BackendType backend_type,
    DecoderStaticCacheUpdateMode update_mode,
    bool write_only,
    const DeterministicFixture & fixture,
    int32_t cache_slot) {
    auto graph = build_execution_graph(backend, backend_type, update_mode, write_only);
    upload_fixture(graph, fixture, cache_slot);
    std::ostringstream label;
    label << "decoder_write_only_cache_test " << (write_only ? "write_only" : "tail")
          << " update_mode=" << static_cast<int>(update_mode)
          << " cache_slot=" << cache_slot;
    const ggml_status status =
        core::compute_backend_graph(backend, graph.graph, nullptr, label.str().c_str());
    if (status != GGML_STATUS_SUCCESS) {
        throw std::runtime_error(
            label.str() + ": graph compute failed with status " + std::to_string(static_cast<int>(status)));
    }
    ggml_backend_synchronize(backend);
    CacheSnapshot snapshot;
    snapshot.key.resize(static_cast<size_t>(ggml_nbytes(graph.cache_key.tensor)));
    snapshot.value.resize(static_cast<size_t>(ggml_nbytes(graph.cache_value.tensor)));
    ggml_backend_tensor_get(graph.cache_key.tensor, snapshot.key.data(), 0, snapshot.key.size());
    ggml_backend_tensor_get(graph.cache_value.tensor, snapshot.value.data(), 0, snapshot.value.size());
    return snapshot;
}

void require_exact_bytes(
    const std::vector<uint8_t> & actual,
    const std::vector<uint8_t> & expected,
    const std::string & label) {
    require(actual.size() == expected.size(), label + " size mismatch");
    if (std::memcmp(actual.data(), expected.data(), actual.size()) == 0) {
        return;
    }
    std::ostringstream message;
    message << label << " mismatch";
    if (actual.size() % sizeof(ggml_fp16_t) == 0) {
        const size_t elements = actual.size() / sizeof(ggml_fp16_t);
        for (size_t i = 0; i < elements; ++i) {
            ggml_fp16_t actual_bits = 0;
            ggml_fp16_t expected_bits = 0;
            std::memcpy(&actual_bits, actual.data() + i * sizeof(ggml_fp16_t), sizeof(ggml_fp16_t));
            std::memcpy(&expected_bits, expected.data() + i * sizeof(ggml_fp16_t), sizeof(ggml_fp16_t));
            if (actual_bits != expected_bits) {
                message << " at f16 index " << i
                        << " (slot " << (i / static_cast<size_t>(kKvHeads * kExecutionHeadDim)) << ")"
                        << ": actual=0x" << std::hex << static_cast<unsigned>(actual_bits)
                        << " (" << std::dec << ggml_fp16_to_fp32(actual_bits) << ")"
                        << " expected=0x" << std::hex << static_cast<unsigned>(expected_bits)
                        << " (" << std::dec << ggml_fp16_to_fp32(expected_bits) << ")";
                break;
            }
        }
    }
    throw std::runtime_error(message.str());
}

void require_slot_changed(
    const std::vector<uint8_t> & actual,
    const std::vector<uint8_t> & initial,
    int64_t slot,
    size_t slot_bytes,
    const std::string & label) {
    const size_t begin = static_cast<size_t>(slot) * slot_bytes;
    require(actual.size() == initial.size() && begin + slot_bytes <= actual.size(),
        label + " slot range invalid");
    if (std::memcmp(actual.data() + begin, initial.data() + begin, slot_bytes) == 0) {
        throw std::runtime_error(label + " slot " + std::to_string(slot) + " did not change");
    }
}

void require_slot_unchanged(
    const std::vector<uint8_t> & actual,
    const std::vector<uint8_t> & initial,
    int64_t slot,
    size_t slot_bytes,
    const std::string & label) {
    const size_t begin = static_cast<size_t>(slot) * slot_bytes;
    require(actual.size() == initial.size() && begin + slot_bytes <= actual.size(),
        label + " slot range invalid");
    if (std::memcmp(actual.data() + begin, initial.data() + begin, slot_bytes) != 0) {
        throw std::runtime_error(label + " slot " + std::to_string(slot) + " changed unexpectedly");
    }
}

void test_numerical_cache_parity(
    core::BackendType backend_type,
    const char * backend_name,
    const DeterministicFixture & fixture) {
    BackendHandle backend(backend_type, 4);
    struct ModeCase {
        DecoderStaticCacheUpdateMode mode;
        const char * name;
    };
    const ModeCase modes[] = {
        {DecoderStaticCacheUpdateMode::DirectSetRows, "DirectSetRows"},
        {DecoderStaticCacheUpdateMode::ScratchTail, "ScratchTail"},
    };
    const size_t slot_bytes =
        static_cast<size_t>(kKvHeads * kExecutionHeadDim * sizeof(ggml_fp16_t));
    require(slot_bytes * static_cast<size_t>(kCacheSteps) == fixture.initial_key.size(),
        "cache key slot layout mismatch");
    require(slot_bytes * static_cast<size_t>(kCacheSteps) == fixture.initial_value.size(),
        "cache value slot layout mismatch");
    for (const auto & mode : modes) {
        for (const int32_t cache_slot : {int32_t{0}, int32_t{2}}) {
            const int32_t target_slot =
                mode.mode == DecoderStaticCacheUpdateMode::DirectSetRows
                    ? cache_slot
                    : static_cast<int32_t>(kCacheSteps - 1);
            const auto tail = run_cache_case(
                backend.handle, backend_type, mode.mode, false, fixture, cache_slot);
            const auto write_only = run_cache_case(
                backend.handle, backend_type, mode.mode, true, fixture, cache_slot);
            const std::string label = std::string("backend=") + backend_name +
                " mode=" + mode.name + " cache_slot=" + std::to_string(cache_slot);
            require_exact_bytes(write_only.key, tail.key, label + " cache_key Tail vs WriteOnly");
            require_exact_bytes(write_only.value, tail.value, label + " cache_value Tail vs WriteOnly");
            require_slot_changed(tail.key, fixture.initial_key, target_slot, slot_bytes,
                label + " Tail cache_key target");
            require_slot_changed(write_only.key, fixture.initial_key, target_slot, slot_bytes,
                label + " WriteOnly cache_key target");
            require_slot_changed(tail.value, fixture.initial_value, target_slot, slot_bytes,
                label + " Tail cache_value target");
            require_slot_changed(write_only.value, fixture.initial_value, target_slot, slot_bytes,
                label + " WriteOnly cache_value target");
            for (int64_t slot = 0; slot < kCacheSteps; ++slot) {
                if (slot == target_slot) {
                    continue;
                }
                require_slot_unchanged(tail.key, fixture.initial_key, slot, slot_bytes,
                    label + " Tail cache_key untouched");
                require_slot_unchanged(write_only.key, fixture.initial_key, slot, slot_bytes,
                    label + " WriteOnly cache_key untouched");
                require_slot_unchanged(tail.value, fixture.initial_value, slot, slot_bytes,
                    label + " Tail cache_value untouched");
                require_slot_unchanged(write_only.value, fixture.initial_value, slot, slot_bytes,
                    label + " WriteOnly cache_value untouched");
            }
            std::cout << "decoder_write_only_cache_test: parity ok backend=" << backend_name
                      << " mode=" << mode.name << " cache_slot=" << cache_slot
                      << " target_slot=" << target_slot << "\n";
        }
    }
}

}  // namespace

int main() {
    try {
        test_metal_q8_0_pair_lowering_policy();
        test_write_only_builds_cache_updates_without_attention();
        test_write_only_scratch_tail_updates();
        test_default_static_cache_build_unchanged();
        const auto fixture = make_fixture();
        test_numerical_cache_parity(core::BackendType::Cpu, "Cpu", fixture);
        if (backend_available(core::BackendType::Metal)) {
            test_numerical_cache_parity(core::BackendType::Metal, "Metal", fixture);
        } else {
            std::cout << "decoder_write_only_cache_test: skipping Metal numerical parity (Metal backend unavailable)\n";
        }
        std::cout << "decoder_write_only_cache_test: ok\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "decoder_write_only_cache_test: failed: " << ex.what() << "\n";
        return 1;
    }
}
