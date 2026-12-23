#include "engine/framework/core/module.h"
#include "engine/framework/modules/transformers/decoder.h"

#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

namespace core = engine::core;
using namespace engine::modules;

constexpr size_t kGraphBytes = 8 * 1024 * 1024;
constexpr size_t kGraphNodes = 2048;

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
    constexpr int64_t hidden = 64;
    constexpr int64_t heads = 4;
    constexpr int64_t kv_heads = 2;
    constexpr int64_t head_dim = 16;
    constexpr int64_t intermediate = 32;
    constexpr int64_t q_out = heads * head_dim;
    constexpr int64_t kv_out = kv_heads * head_dim;
    constexpr int64_t qkv_out = q_out + 2 * kv_out;
    constexpr int64_t cache_steps = 4;

    const auto input = make_tensor(ctx, GGML_TYPE_F32, {1, 1, hidden});
    const auto positions = make_tensor(ctx, GGML_TYPE_I32, {1});
    const auto cache_key = make_tensor(ctx, GGML_TYPE_F16, {1, cache_steps, kv_heads, head_dim});
    const auto cache_value = make_tensor(ctx, GGML_TYPE_F16, {1, cache_steps, kv_heads, head_dim});
    const auto cache_slot = make_tensor(ctx, GGML_TYPE_I64, {1});
    const auto attention_mask = make_tensor(ctx, GGML_TYPE_F16, {1, 1, 1, cache_steps});

    DecoderLayerWeights weights;
    weights.input_norm = {make_tensor(ctx, GGML_TYPE_F32, {hidden}), std::nullopt};
    weights.q_norm = {make_tensor(ctx, GGML_TYPE_F32, {head_dim}), std::nullopt};
    weights.k_norm = {make_tensor(ctx, GGML_TYPE_F32, {head_dim}), std::nullopt};
    weights.post_norm = {make_tensor(ctx, GGML_TYPE_F32, {hidden}), std::nullopt};
    weights.self_attention.qkv_weight =
        make_tensor(ctx, GGML_TYPE_Q8_0, {qkv_out, hidden});
    weights.self_attention.out_weight = make_tensor(ctx, GGML_TYPE_F32, {hidden, hidden});
    weights.mlp.gate_up_proj = LinearWeights{
        make_tensor(ctx, GGML_TYPE_F32, {intermediate * 2, hidden}),
        std::nullopt,
    };
    weights.mlp.down_proj = {
        make_tensor(ctx, GGML_TYPE_F32, {hidden, intermediate}),
        std::nullopt,
    };

    DecoderLayerConfig config;
    config.hidden_size = hidden;
    config.num_attention_heads = heads;
    config.num_key_value_heads = kv_heads;
    config.head_dim = head_dim;
    config.intermediate_size = intermediate;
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

}  // namespace

int main() {
    try {
        test_write_only_builds_cache_updates_without_attention();
        test_write_only_scratch_tail_updates();
        test_default_static_cache_build_unchanged();
        std::cout << "decoder_write_only_cache_test: ok\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "decoder_write_only_cache_test: failed: " << ex.what() << "\n";
        return 1;
    }
}
