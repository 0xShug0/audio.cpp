#include "engine/framework/core/backend.h"
#include "engine/framework/core/module.h"
#include "engine/framework/modules/transformers/decoder.h"

#include <ggml-backend.h>
#include <ggml-cpp.h>
#include <ggml.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iostream>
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

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

bool is_round_bf16(const ggml_tensor * node) {
    return node != nullptr && node->op == GGML_OP_UNARY &&
        ggml_get_unary_op(node) == GGML_UNARY_OP_ROUND_BF16;
}

int count_op(ggml_cgraph * graph, ggml_op op) {
    int count = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        count += node != nullptr && node->op == op ? 1 : 0;
    }
    return count;
}

std::string graph_dump(ggml_cgraph * graph) {
    std::ostringstream out;
    out << "nodes=" << ggml_graph_n_nodes(graph) << '\n';
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        if (node == nullptr) {
            out << i << ":null\n";
            continue;
        }
        out << i << ":" << (is_round_bf16(node) ? "ROUND_BF16" : ggml_op_name(node->op))
            << " ne=[" << node->ne[0] << "," << node->ne[1] << "," << node->ne[2] << "," << node->ne[3] << "]"
            << " nb=[" << node->nb[0] << "," << node->nb[1] << "," << node->nb[2] << "," << node->nb[3] << "]"
            << " offs=" << node->view_offs << " type=" << ggml_type_name(node->type);
        if (node->src[0] != nullptr) {
            out << " src0=" << (is_round_bf16(node->src[0]) ? "ROUND_BF16" : ggml_op_name(node->src[0]->op));
        }
        out << '\n';
    }
    return out.str();
}

core::TensorValue make_tensor(
    core::ModuleBuildContext & ctx,
    ggml_type type,
    std::initializer_list<int64_t> dims) {
    return core::make_tensor(ctx, type, core::TensorShape::from_dims(dims));
}

std::vector<ggml_tensor *> graph_nodes(ggml_cgraph * graph) {
    std::vector<ggml_tensor *> nodes;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        nodes.push_back(ggml_graph_node(graph, i));
    }
    return nodes;
}

core::TensorValue make_offset_view(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & base,
    const core::TensorShape & shape,
    size_t offset_bytes,
    bool contiguous_rows = true) {
    const auto dims = core::to_ggml_dims(shape);
    const size_t element_size = ggml_type_size(base.type);
    ggml_tensor * view = nullptr;
    if (shape.rank == 4) {
        const size_t nb1 = contiguous_rows ? element_size * dims[0] : element_size * (dims[0] + 4);
        const size_t nb2 = nb1 * dims[1];
        const size_t nb3 = nb2 * dims[2];
        view = ggml_view_4d(ctx.ggml, base.tensor, dims[0], dims[1], dims[2], dims[3],
            nb1, nb2, nb3, offset_bytes);
    } else if (shape.rank == 3) {
        const size_t nb1 = contiguous_rows ? element_size * dims[0] : element_size * (dims[0] + 4);
        const size_t nb2 = nb1 * dims[1];
        view = ggml_view_3d(ctx.ggml, base.tensor, dims[0], dims[1], dims[2], nb1, nb2, offset_bytes);
    } else {
        throw std::runtime_error("unsupported test view rank");
    }
    return core::wrap_tensor(view, shape, base.type);
}

void test_layout_predicate_and_ensure() {
    ggml_context_ptr ggml(ggml_init({kGraphBytes, nullptr, true}));
    require(ggml != nullptr, "failed to initialize layout test context");

    core::ModuleBuildContext metal_ctx{ggml.get(), "layout_test", core::BackendType::Metal};
    core::ModuleBuildContext cpu_ctx{ggml.get(), "layout_test", core::BackendType::Cpu};
    const auto base = make_tensor(metal_ctx, GGML_TYPE_F32, {1, 1, 1, 128});

    // 16-byte aligned single-row offset view, [1,1,4,16].
    const auto single_row = make_offset_view(metal_ctx, base, core::TensorShape::from_dims({1, 1, 4, 16}), 64);
    require(core::has_single_row_offset_view_layout(single_row),
        "single-row aligned offset view must be recognized");
    // Generic ensure_backend_addressable_layout stays unchanged on all backends
    // so unrelated callers keep receiving zero-offset contiguous tensors.
    const auto metal_generic = core::ensure_backend_addressable_layout(metal_ctx, single_row);
    require(metal_generic.tensor != single_row.tensor && metal_generic.tensor->op == GGML_OP_CONT,
        "generic ensure_backend_addressable_layout must still materialize offset views on Metal");
    require(metal_generic.tensor->view_offs == 0,
        "materialized Metal layout must have zero view offset");
    const auto cpu_result = core::ensure_backend_addressable_layout(cpu_ctx, single_row);
    require(cpu_result.tensor != single_row.tensor && cpu_result.tensor->op == GGML_OP_CONT,
        "non-Metal must materialize single-row offset view");
    require(cpu_result.tensor->view_offs == 0,
        "materialized CPU layout must have zero view offset");

    // Rank-3 packed QKV slice shape [1,1,64] with offset 64 bytes.
    const auto slice = make_offset_view(metal_ctx, base, core::TensorShape::from_dims({1, 1, 64}), 64);
    require(core::has_single_row_offset_view_layout(slice),
        "single-row rank-3 offset slice must be recognized");

    const auto misaligned = make_offset_view(metal_ctx, base, core::TensorShape::from_dims({1, 1, 4, 16}), 8);
    require(!core::has_single_row_offset_view_layout(misaligned),
        "misaligned offset view must not be accepted");

    const auto unshifted = make_offset_view(metal_ctx, base, core::TensorShape::from_dims({1, 1, 4, 16}), 0);
    require(!core::has_single_row_offset_view_layout(unshifted),
        "zero-offset view is not an offset view");
    require(core::has_backend_addressable_layout(unshifted.tensor),
        "zero-offset contiguous view stays addressable");

    const auto multi_row = make_offset_view(metal_ctx, base, core::TensorShape::from_dims({1, 2, 2, 16}), 64);
    require(!core::has_single_row_offset_view_layout(multi_row),
        "multi-step offset view must not be recognized as single-row");

    const auto batched = make_offset_view(metal_ctx, base, core::TensorShape::from_dims({2, 1, 2, 16}), 64);
    require(!core::has_single_row_offset_view_layout(batched),
        "batched offset view must not be recognized as single-row");

    const auto non_contiguous = make_offset_view(
        metal_ctx, base, core::TensorShape::from_dims({1, 1, 4, 16}), 64, false);
    require(!core::has_single_row_offset_view_layout(non_contiguous),
        "non-contiguous offset view must not be recognized");

    const auto f16_base = make_tensor(metal_ctx, GGML_TYPE_F16, {1, 1, 1, 128});
    const auto f16_view = make_offset_view(metal_ctx, f16_base, core::TensorShape::from_dims({1, 1, 4, 16}), 64);
    require(!core::has_single_row_offset_view_layout(f16_view),
        "non-F32 offset view must not be recognized");
}

struct LayerGraph {
    ggml_context_ptr ggml;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * output = nullptr;
    ggml_tensor * key_cache = nullptr;
    ggml_tensor * value_cache = nullptr;
    ggml_tensor * cache_slot = nullptr;
    int64_t q_out = 0;
    int64_t kv_out = 0;
    int64_t heads = 0;
    int64_t head_dim = 0;
    int64_t kv_heads = 0;
    size_t k_offset = 0;
    size_t v_offset = 0;
};

enum class GraphKind {
    Tail,
    WriteOnly,
    Block,
    Eager,
    Batched,
};

struct GraphSpec {
    core::BackendType backend_type = core::BackendType::Metal;
    bool use_qk_norm = true;
    bool after_qkv_projection = true;
    int64_t heads = 4;
    int64_t kv_heads = 2;
    int64_t head_dim = 16;
    DecoderStaticCacheSetRowsMode set_rows_mode = DecoderStaticCacheSetRowsMode::BackendViewOptimized;
    bool rounded_custom_rope = false;
    std::array<int64_t, 3> input_dims = {1, 1, 64};
    GraphKind kind = GraphKind::Tail;
};

LayerGraph build_layer_graph(const GraphSpec & spec) {
    LayerGraph result;
    result.ggml.reset(ggml_init({kGraphBytes, nullptr, true}));
    require(result.ggml != nullptr, "failed to initialize decoder graph test context");

    core::ModuleBuildContext ctx{result.ggml.get(), "decoder_offset_view_test", spec.backend_type};
    constexpr int64_t hidden = 64;
    constexpr int64_t intermediate = 32;
    const int64_t q_out = spec.heads * spec.head_dim;
    const int64_t kv_out = spec.kv_heads * spec.head_dim;
    const int64_t qkv_out = q_out + 2 * kv_out;
    constexpr int64_t cache_steps = 4;
    result.q_out = q_out;
    result.kv_out = kv_out;
    result.heads = spec.heads;
    result.head_dim = spec.head_dim;
    result.kv_heads = spec.kv_heads;
    result.k_offset = static_cast<size_t>(q_out) * sizeof(float);
    result.v_offset = static_cast<size_t>(q_out + kv_out) * sizeof(float);

    const auto input = make_tensor(ctx, GGML_TYPE_F32, {spec.input_dims[0], spec.input_dims[1], spec.input_dims[2]});
    const int64_t batch = spec.input_dims[0];
    const int64_t steps = spec.input_dims[1];
    const bool batched = spec.kind == GraphKind::Batched;
    const auto positions = make_tensor(ctx, GGML_TYPE_I32, {batched ? batch : steps});
    const auto cache_key = make_tensor(
        ctx, GGML_TYPE_F16, {batched ? batch : 1, cache_steps, spec.kv_heads, spec.head_dim});
    const auto cache_value = make_tensor(
        ctx, GGML_TYPE_F16, {batched ? batch : 1, cache_steps, spec.kv_heads, spec.head_dim});
    const auto cache_slot = make_tensor(
        ctx,
        (batched || spec.kind == GraphKind::Block) ? GGML_TYPE_I32 : GGML_TYPE_I64,
        {batched ? batch : (spec.kind == GraphKind::Block ? steps : 1)});
    const auto attention_mask = spec.kind == GraphKind::Eager
        ? make_tensor(ctx, GGML_TYPE_F16, {1, 1, steps, steps})
        : make_tensor(ctx, GGML_TYPE_F16, {batched ? batch : 1, 1, 1, cache_steps});
    result.key_cache = cache_key.tensor;
    result.value_cache = cache_value.tensor;
    result.cache_slot = cache_slot.tensor;

    DecoderLayerWeights weights;
    weights.input_norm = {make_tensor(ctx, GGML_TYPE_F32, {hidden}), std::nullopt};
    weights.q_norm = {make_tensor(ctx, GGML_TYPE_F32, {spec.head_dim}), std::nullopt};
    weights.k_norm = {make_tensor(ctx, GGML_TYPE_F32, {spec.head_dim}), std::nullopt};
    weights.post_norm = {make_tensor(ctx, GGML_TYPE_F32, {hidden}), std::nullopt};
    weights.self_attention.qkv_weight =
        make_tensor(ctx, GGML_TYPE_Q8_0, {qkv_out, hidden});
    weights.self_attention.out_weight = make_tensor(ctx, GGML_TYPE_F32, {hidden, q_out});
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
    config.num_attention_heads = spec.heads;
    config.num_key_value_heads = spec.kv_heads;
    config.head_dim = spec.head_dim;
    config.intermediate_size = intermediate;
    config.rms_norm_eps = 1e-5f;
    config.rope_type = GGML_ROPE_TYPE_NORMAL;
    if (spec.rounded_custom_rope) {
        RoPEConfig custom_rope{spec.head_dim, GGML_ROPE_TYPE_NEOX, 10000.0f};
        custom_rope.intermediate_round_type = GGML_TYPE_BF16;
        config.rope = custom_rope;
    }
    config.qkv_layout = DecoderQKVLayout::PackedQKV;
    config.use_qk_norm = spec.use_qk_norm;
    config.position_encoding = DecoderPositionEncoding::Rotary;
    config.activation_cast.enabled = true;
    config.activation_cast.type = GGML_TYPE_BF16;
    config.activation_cast.fused_round = true;
    config.activation_cast.after_input_norm = true;
    config.activation_cast.after_qkv_projection = spec.after_qkv_projection;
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
    config.runtime.static_cache.update_mode = DecoderStaticCacheUpdateMode::DirectSetRows;
    config.runtime.static_cache.set_rows_mode = spec.set_rows_mode;
    config.runtime.mlp.mode = DecoderMLPMode::PackedGateUp;

    result.graph = ggml_new_graph_custom(result.ggml.get(), kGraphNodes, false);
    const DecoderLayerModule layer(config);
    DecoderLayerOutputs outputs;
    switch (spec.kind) {
        case GraphKind::Tail:
            outputs = layer.build_with_static_cache_tail(ctx, result.graph, input, positions, weights,
                cache_key, cache_value, cache_slot, attention_mask);
            ggml_build_forward_expand(result.graph, outputs.output.tensor);
            result.output = outputs.output.tensor;
            break;
        case GraphKind::WriteOnly:
            layer.build_with_static_cache_write_only(ctx, result.graph, input, positions, weights,
                cache_key, cache_value, cache_slot);
            break;
        case GraphKind::Block:
            outputs = layer.build_with_static_cache_block(ctx, result.graph, input, positions, weights,
                cache_key, cache_value, cache_slot, attention_mask);
            ggml_build_forward_expand(result.graph, outputs.output.tensor);
            result.output = outputs.output.tensor;
            break;
        case GraphKind::Eager:
            outputs = layer.build(ctx, input, positions, weights, std::nullopt, std::nullopt,
                attention_mask);
            ggml_build_forward_expand(result.graph, outputs.output.tensor);
            result.output = outputs.output.tensor;
            break;
        case GraphKind::Batched:
            outputs = layer.build_with_static_cache_tail_batched(ctx, result.graph, input, positions, weights,
                cache_key, cache_value, cache_slot, attention_mask);
            ggml_build_forward_expand(result.graph, outputs.output.tensor);
            result.output = outputs.output.tensor;
            break;
    }
    return result;
}

void dump_if_requested(const char * label, ggml_cgraph * graph) {
    if (std::getenv("DECODER_OFFSET_VIEW_TEST_DUMP") != nullptr) {
        std::cout << "=== " << label << " ===\n" << graph_dump(graph);
    }
}

void test_single_row_metal_graph(bool use_qk_norm, bool after_qkv_projection, GraphKind kind) {
    GraphSpec spec;
    spec.backend_type = core::BackendType::Metal;
    spec.use_qk_norm = use_qk_norm;
    spec.after_qkv_projection = after_qkv_projection;
    spec.kind = kind;
    const auto layer = build_layer_graph(spec);
    dump_if_requested(use_qk_norm ? "single_row_slow_metal" : "single_row_fast_metal", layer.graph);
    const auto nodes = graph_nodes(layer.graph);
    const int expected_cont = kind == GraphKind::WriteOnly ? 0 : 1;
    const int cont_count = count_op(layer.graph, GGML_OP_CONT);
    require(cont_count == expected_cont,
        "single-row Metal graph expected " + std::to_string(expected_cont) + " CONT ops, got " +
        std::to_string(cont_count) + "\n" + graph_dump(layer.graph));

    int packed_rounds = 0;
    for (const auto * node : nodes) {
        if (!is_round_bf16(node) || node->ne[0] != layer.q_out + 2 * layer.kv_out) {
            continue;
        }
        const auto * src = node->src[0];
        require(src != nullptr && ggml_are_same_shape(src, node) && src->view_offs == 0 &&
                ggml_is_contiguous(src), "packed QKV round must consume the contiguous projection output");
        ++packed_rounds;
    }
    require(packed_rounds == (after_qkv_projection ? 1 : 0),
        "unexpected packed QKV round count " + std::to_string(packed_rounds));
    for (const auto * node : nodes) {
        if (!is_round_bf16(node) || node->src[0] == nullptr || node->src[0]->op != GGML_OP_VIEW) {
            continue;
        }
        const auto * slice_src = node->src[0];
        require(slice_src->src[0] == nullptr ||
                slice_src->src[0]->ne[0] != layer.q_out + 2 * layer.kv_out ||
                (slice_src->ne[0] != layer.q_out && slice_src->ne[0] != layer.kv_out),
            "single-row Metal graph must not round decoupled Q/K/V slices");
    }

    ggml_tensor * k_slice = nullptr;
    ggml_tensor * q_slice = nullptr;
    ggml_tensor * v_slice = nullptr;
    for (const auto * node : nodes) {
        if (node->op != GGML_OP_VIEW || node->ne[1] != 1 || node->ne[2] != 1 || node->ne[3] != 1 ||
            node->src[0] == nullptr || node->src[0]->ne[0] != layer.q_out + 2 * layer.kv_out) {
            continue;
        }
        if (node->ne[0] == layer.q_out && node->view_offs == 0) {
            q_slice = const_cast<ggml_tensor *>(node);
        } else if (node->ne[0] == layer.kv_out && node->view_offs == layer.k_offset) {
            k_slice = const_cast<ggml_tensor *>(node);
        } else if (node->ne[0] == layer.kv_out && node->view_offs == layer.v_offset) {
            v_slice = const_cast<ggml_tensor *>(node);
        }
    }
    require(k_slice != nullptr && v_slice != nullptr,
        "expected K/V slice views at offsets " + std::to_string(layer.k_offset) + "/" +
        std::to_string(layer.v_offset));
    require(ggml_is_contiguous(k_slice) && ggml_is_contiguous(v_slice),
        "K/V slice views must stay contiguous");
    if (kind != GraphKind::WriteOnly) {
        require(q_slice != nullptr && ggml_is_contiguous(q_slice),
            "expected contiguous Q slice view at offset 0");
    }

    auto find_head_view = [&](size_t offset, int64_t heads) -> ggml_tensor * {
        for (const auto * node : nodes) {
            if (node->op == GGML_OP_RESHAPE && node->view_offs == offset &&
                node->ne[0] == layer.head_dim && node->ne[1] == heads &&
                node->ne[2] == 1 && node->ne[3] == 1) {
                return const_cast<ggml_tensor *>(node);
            }
        }
        return nullptr;
    };
    auto * k_heads_view = find_head_view(layer.k_offset, layer.kv_heads);
    auto * v_heads_view = find_head_view(layer.v_offset, layer.kv_heads);
    require(k_heads_view != nullptr && v_heads_view != nullptr,
        "K/V head reshape views must preserve slice offsets");
    for (const auto * view : {k_heads_view, v_heads_view}) {
        require(view->nb[0] == sizeof(float) &&
                view->nb[1] == static_cast<size_t>(layer.head_dim) * sizeof(float) &&
                view->nb[2] == static_cast<size_t>(layer.kv_out) * sizeof(float) &&
                view->nb[3] == view->nb[2],
            "head-reshaped KV offset view must preserve contiguous head strides");
    }
    for (const auto * node : nodes) {
        if (node->op == GGML_OP_CONT) {
            require(node->src[0] != k_heads_view && node->src[0] != v_heads_view &&
                    node->src[0] != k_slice && node->src[0] != v_slice,
                "single-row Metal graph must not materialize K/V offset views");
        }
    }

    int k_norm_nodes = 0;
    for (const auto * node : nodes) {
        if (node->op == GGML_OP_RMS_NORM && node->src[0] == k_heads_view) {
            ++k_norm_nodes;
            require(k_heads_view->view_offs == layer.k_offset, "K norm must enter on the offset view");
        }
    }
    require(k_norm_nodes == (use_qk_norm ? 1 : 0),
        "unexpected K RMSNorm node count " + std::to_string(k_norm_nodes));

    int rope_k_entries = 0;
    int rope_offset_entries = 0;
    for (const auto * node : nodes) {
        if (node->op != GGML_OP_ROPE) {
            continue;
        }
        const auto * src = node->src[0];
        require(src != nullptr && src->ne[0] == layer.head_dim &&
                (src->ne[1] == layer.heads || src->ne[1] == layer.kv_heads) &&
                src->ne[2] == 1 && src->ne[3] == 1 &&
                src->nb[0] == sizeof(float) &&
                src->nb[1] == static_cast<size_t>(layer.head_dim) * sizeof(float) &&
                src->nb[2] == static_cast<size_t>(src->ne[1] * layer.head_dim) * sizeof(float),
            "RoPE entry strides mismatch");
        if (src->ne[1] == layer.kv_heads) {
            ++rope_k_entries;
        }
        if (src->view_offs == layer.k_offset) {
            ++rope_offset_entries;
        }
    }
    require(rope_k_entries == 1, "expected one K RoPE node");
    if (!use_qk_norm) {
        require(rope_offset_entries == 1, "fast RoPE must consume the offset K head view directly");
    } else {
        require(rope_offset_entries == 0, "slow RoPE entry follows fresh norm outputs");
    }

    int set_rows_count = 0;
    int offset_row_count = 0;
    for (const auto * node : nodes) {
        if (node->op != GGML_OP_SET_ROWS) {
            continue;
        }
        ++set_rows_count;
        const auto * row = node->src[0];
        require(row != nullptr && row->op == GGML_OP_VIEW && row->ne[0] == layer.kv_out &&
                row->ne[1] == 1, "set-rows must consume a flattened KV row view");
        if (row->view_offs == layer.v_offset) {
            ++offset_row_count;
            require(row->src[0] == v_heads_view, "value row must come from the V head view");
            require(row->nb[0] == sizeof(float) &&
                    row->nb[1] == static_cast<size_t>(layer.kv_out) * sizeof(float),
                "flattened value row strides mismatch");
            require(node->src[2] == layer.value_cache,
                "value set-rows must write the value cache");
        }
    }
    require(set_rows_count == 2, "both KV caches must use set-rows");
    require(offset_row_count == 1, "one set-rows row must retain the V slice offset");
}

void require_slice_rounds_kept(const LayerGraph & layer, const std::string & label) {
    int packed_rounds = 0;
    int slice_rounds = 0;
    for (int i = 0; i < ggml_graph_n_nodes(layer.graph); ++i) {
        const auto * node = ggml_graph_node(layer.graph, i);
        if (!is_round_bf16(node)) {
            continue;
        }
        if (node->ne[0] == layer.q_out + 2 * layer.kv_out) {
            ++packed_rounds;
        }
        if (node->src[0] != nullptr && node->src[0]->op == GGML_OP_VIEW &&
            node->src[0]->src[0] != nullptr &&
            node->src[0]->src[0]->ne[0] == layer.q_out + 2 * layer.kv_out) {
            ++slice_rounds;
        }
    }
    require(packed_rounds == 0, label + " must keep the per-slice QKV cast placement");
    require(slice_rounds == 3, label + " must round Q/K/V slices separately, got " +
        std::to_string(slice_rounds));
}

void test_non_metal_and_guard_paths_unchanged() {
    {
        GraphSpec spec;
        spec.backend_type = core::BackendType::Cpu;
        const auto cpu = build_layer_graph(spec);
        dump_if_requested("single_row_cpu", cpu.graph);
        require(count_op(cpu.graph, GGML_OP_CONT) == 1,
            "non-Metal single-row graph keeps only the Q-head transpose copy");
        require_slice_rounds_kept(cpu, "non-Metal single-row");
    }
    {
        GraphSpec spec;
        spec.input_dims = {1, 3, 64};
        spec.kind = GraphKind::Eager;
        const auto prefill = build_layer_graph(spec);
        dump_if_requested("prefill_metal", prefill.graph);
        require_slice_rounds_kept(prefill, "prefill multi-row");
    }
    {
        GraphSpec spec;
        spec.input_dims = {1, 2, 64};
        spec.kind = GraphKind::Block;
        const auto block = build_layer_graph(spec);
        dump_if_requested("block_metal", block.graph);
        require_slice_rounds_kept(block, "paired block");
    }
    {
        GraphSpec spec;
        spec.input_dims = {2, 1, 64};
        spec.kind = GraphKind::Batched;
        const auto batched = build_layer_graph(spec);
        dump_if_requested("batched_metal", batched.graph);
        require_slice_rounds_kept(batched, "batched");
    }
    {
        GraphSpec spec;
        spec.set_rows_mode = DecoderStaticCacheSetRowsMode::Exact;
        const auto exact = build_layer_graph(spec);
        dump_if_requested("exact_set_rows_metal", exact.graph);
        require_slice_rounds_kept(exact, "Exact set_rows");
    }
    {
        // q_out = 4, kv_out = 2 -> V slice byte offset = 24 (not 16-byte aligned).
        GraphSpec spec;
        spec.heads = 2;
        spec.kv_heads = 1;
        spec.head_dim = 2;
        const auto misaligned = build_layer_graph(spec);
        dump_if_requested("misaligned_metal", misaligned.graph);
        require_slice_rounds_kept(misaligned, "misaligned KV width");
    }
    {
        GraphSpec spec;
        spec.rounded_custom_rope = true;
        const auto custom_rope = build_layer_graph(spec);
        dump_if_requested("custom_rounded_rope_metal", custom_rope.graph);
        require_slice_rounds_kept(custom_rope, "custom rounded RoPE");
    }
}

struct BackendHandle {
    ggml_backend_t handle = nullptr;
    explicit BackendHandle(ggml_backend_t b) : handle(b) {}
    ~BackendHandle() {
        if (handle != nullptr) {
            ggml_backend_free(handle);
        }
    }
    BackendHandle(const BackendHandle &) = delete;
    BackendHandle & operator=(const BackendHandle &) = delete;
};

std::vector<float> patterned_f32(size_t count, float phase, float scale) {
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) {
        const float x = static_cast<float>(i);
        values[i] = scale * (std::sin(phase + 0.17f * x) + 0.31f * std::cos(phase + 0.09f * x));
    }
    return values;
}

std::vector<uint8_t> encode_f16_bytes(const std::vector<float> & values) {
    std::vector<uint8_t> bytes(values.size() * sizeof(ggml_fp16_t));
    for (size_t i = 0; i < values.size(); ++i) {
        const ggml_fp16_t h = ggml_fp32_to_fp16(values[i]);
        std::memcpy(bytes.data() + i * sizeof(ggml_fp16_t), &h, sizeof(ggml_fp16_t));
    }
    return bytes;
}

std::vector<uint8_t> quantize_q8_0_rows(const std::vector<float> & values, int64_t rows, int64_t cols) {
    require(values.size() == static_cast<size_t>(rows * cols), "Q8_0 input size mismatch");
    const size_t row_bytes = ggml_row_size(GGML_TYPE_Q8_0, cols);
    std::vector<uint8_t> bytes(static_cast<size_t>(rows) * row_bytes);
    for (int64_t r = 0; r < rows; ++r) {
        ggml_quantize_chunk(
            GGML_TYPE_Q8_0,
            values.data() + static_cast<size_t>(r * cols),
            bytes.data() + static_cast<size_t>(r) * row_bytes,
            0,
            1,
            cols,
            nullptr);
    }
    return bytes;
}

struct ExecFixture {
    static constexpr int64_t kHidden = 64;
    static constexpr int64_t kHeads = 4;
    static constexpr int64_t kKvHeads = 2;
    static constexpr int64_t kHeadDim = 32;  // Metal flash attention requires head_dim >= 32.
    static constexpr int64_t kIntermediate = 32;
    static constexpr int64_t kCacheSteps = 4;
    static constexpr int64_t kQOut = kHeads * kHeadDim;
    static constexpr int64_t kKvOut = kKvHeads * kHeadDim;
    static constexpr int64_t kQkvOut = kQOut + 2 * kKvOut;

    std::vector<float> input;
    std::vector<float> input_norm;
    std::vector<float> q_norm;
    std::vector<float> k_norm;
    std::vector<float> post_norm;
    std::vector<uint8_t> qkv_q8_0;
    std::vector<float> out_weight;
    std::vector<float> gate_up;
    std::vector<float> down_proj;
    std::vector<uint8_t> attention_mask;
    std::vector<uint8_t> initial_key;
    std::vector<uint8_t> initial_value;
    int32_t position = 2;
};

ExecFixture make_exec_fixture() {
    ExecFixture f;
    f.input = patterned_f32(static_cast<size_t>(ExecFixture::kHidden), 0.3f, 0.7f);
    f.input_norm = patterned_f32(static_cast<size_t>(ExecFixture::kHidden), 1.1f, 0.15f);
    for (float & w : f.input_norm) {
        w += 1.0f;
    }
    f.q_norm = patterned_f32(static_cast<size_t>(ExecFixture::kHeadDim), 1.7f, 0.15f);
    f.k_norm = patterned_f32(static_cast<size_t>(ExecFixture::kHeadDim), 2.3f, 0.15f);
    f.post_norm = patterned_f32(static_cast<size_t>(ExecFixture::kHidden), 2.9f, 0.15f);
    for (auto * vec : {&f.q_norm, &f.k_norm, &f.post_norm}) {
        for (float & w : *vec) {
            w += 1.0f;
        }
    }
    f.qkv_q8_0 = quantize_q8_0_rows(
        patterned_f32(static_cast<size_t>(ExecFixture::kQkvOut * ExecFixture::kHidden), 0.5f, 0.25f),
        ExecFixture::kQkvOut,
        ExecFixture::kHidden);
    f.out_weight = patterned_f32(static_cast<size_t>(ExecFixture::kHidden * ExecFixture::kQOut), 0.8f, 0.12f);
    f.gate_up = patterned_f32(static_cast<size_t>(ExecFixture::kIntermediate * 2 * ExecFixture::kHidden), 1.4f, 0.14f);
    f.down_proj = patterned_f32(static_cast<size_t>(ExecFixture::kHidden * ExecFixture::kIntermediate), 1.9f, 0.13f);
    f.attention_mask = encode_f16_bytes({0.0f, 0.0f, 0.0f, -1.0e4f});
    const size_t cache_elems = static_cast<size_t>(
        ExecFixture::kCacheSteps * ExecFixture::kKvHeads * ExecFixture::kHeadDim);
    f.initial_key = encode_f16_bytes(patterned_f32(cache_elems, 3.1f, 0.2f));
    f.initial_value = encode_f16_bytes(patterned_f32(cache_elems, 3.7f, 0.2f));
    return f;
}

struct ExecOutput {
    std::vector<float> output;
    std::vector<uint8_t> key;
    std::vector<uint8_t> value;
};

ExecOutput run_metal_tail_case(
    ggml_backend_t backend,
    const ExecFixture & f,
    bool use_qk_norm,
    bool after_qkv_projection,
    DecoderStaticCacheSetRowsMode set_rows_mode,
    int32_t cache_slot) {
    ggml_context_ptr ctx_mem(ggml_init({kExecutionGraphBytes, nullptr, true}));
    require(ctx_mem != nullptr, "failed to initialize Metal execution context");
    core::ModuleBuildContext ctx{ctx_mem.get(), "decoder_offset_views_exec", core::BackendType::Metal};

    auto input = make_tensor(ctx, GGML_TYPE_F32, {1, 1, ExecFixture::kHidden});
    auto positions = make_tensor(ctx, GGML_TYPE_I32, {1});
    auto cache_key = make_tensor(
        ctx, GGML_TYPE_F16, {1, ExecFixture::kCacheSteps, ExecFixture::kKvHeads, ExecFixture::kHeadDim});
    auto cache_value = make_tensor(
        ctx, GGML_TYPE_F16, {1, ExecFixture::kCacheSteps, ExecFixture::kKvHeads, ExecFixture::kHeadDim});
    auto slot = make_tensor(ctx, GGML_TYPE_I32, {1});
    auto mask = make_tensor(ctx, GGML_TYPE_F16, {1, 1, 1, ExecFixture::kCacheSteps});

    DecoderLayerWeights weights;
    weights.input_norm = {make_tensor(ctx, GGML_TYPE_F32, {ExecFixture::kHidden}), std::nullopt};
    weights.q_norm = {make_tensor(ctx, GGML_TYPE_F32, {ExecFixture::kHeadDim}), std::nullopt};
    weights.k_norm = {make_tensor(ctx, GGML_TYPE_F32, {ExecFixture::kHeadDim}), std::nullopt};
    weights.post_norm = {make_tensor(ctx, GGML_TYPE_F32, {ExecFixture::kHidden}), std::nullopt};
    weights.self_attention.qkv_weight = make_tensor(ctx, GGML_TYPE_Q8_0, {ExecFixture::kQkvOut, ExecFixture::kHidden});
    weights.self_attention.out_weight = make_tensor(ctx, GGML_TYPE_F32, {ExecFixture::kHidden, ExecFixture::kQOut});
    weights.mlp.gate_up_proj = LinearWeights{
        make_tensor(ctx, GGML_TYPE_F32, {ExecFixture::kIntermediate * 2, ExecFixture::kHidden}),
        std::nullopt,
    };
    weights.mlp.down_proj = {
        make_tensor(ctx, GGML_TYPE_F32, {ExecFixture::kHidden, ExecFixture::kIntermediate}),
        std::nullopt,
    };

    DecoderLayerConfig config;
    config.hidden_size = ExecFixture::kHidden;
    config.num_attention_heads = ExecFixture::kHeads;
    config.num_key_value_heads = ExecFixture::kKvHeads;
    config.head_dim = ExecFixture::kHeadDim;
    config.intermediate_size = ExecFixture::kIntermediate;
    config.rms_norm_eps = 1e-5f;
    config.rope_type = GGML_ROPE_TYPE_NORMAL;
    config.qkv_layout = DecoderQKVLayout::PackedQKV;
    config.use_qk_norm = use_qk_norm;
    config.position_encoding = DecoderPositionEncoding::Rotary;
    config.activation_cast.enabled = true;
    config.activation_cast.type = GGML_TYPE_BF16;
    config.activation_cast.fused_round = true;
    config.activation_cast.after_input_norm = true;
    config.activation_cast.after_qkv_projection = after_qkv_projection;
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
    config.runtime.static_cache.update_mode = DecoderStaticCacheUpdateMode::DirectSetRows;
    config.runtime.static_cache.set_rows_mode = set_rows_mode;
    config.runtime.mlp.mode = DecoderMLPMode::PackedGateUp;

    ggml_cgraph * graph = ggml_new_graph_custom(ctx_mem.get(), kExecutionGraphNodes, false);
    require(graph != nullptr, "failed to allocate Metal execution graph");
    const auto outputs = DecoderLayerModule(config).build_with_static_cache_tail(
        ctx, graph, input, positions, weights, cache_key, cache_value, slot, mask);
    ggml_build_forward_expand(graph, outputs.output.tensor);

    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx_mem.get(), backend));
    require(buffer != nullptr, "failed to allocate Metal execution tensors");

    core::write_tensor_f32(input, f.input);
    core::write_tensor_i32(positions, {f.position});
    core::write_tensor_i32(slot, {cache_slot});
    ggml_backend_tensor_set(mask.tensor, f.attention_mask.data(), 0, f.attention_mask.size());
    ggml_backend_tensor_set(cache_key.tensor, f.initial_key.data(), 0, f.initial_key.size());
    ggml_backend_tensor_set(cache_value.tensor, f.initial_value.data(), 0, f.initial_value.size());
    core::write_tensor_f32(*weights.input_norm.weight, f.input_norm);
    core::write_tensor_f32(*weights.q_norm.weight, f.q_norm);
    core::write_tensor_f32(*weights.k_norm.weight, f.k_norm);
    core::write_tensor_f32(*weights.post_norm.weight, f.post_norm);
    ggml_backend_tensor_set(
        weights.self_attention.qkv_weight->tensor, f.qkv_q8_0.data(), 0, f.qkv_q8_0.size());
    core::write_tensor_f32(weights.self_attention.out_weight, f.out_weight);
    core::write_tensor_f32(weights.mlp.gate_up_proj->weight, f.gate_up);
    core::write_tensor_f32(weights.mlp.down_proj.weight, f.down_proj);

    const ggml_status status = core::compute_backend_graph(backend, graph, nullptr, "decoder_offset_views_exec");
    require(status == GGML_STATUS_SUCCESS,
        "Metal execution graph compute failed with status " + std::to_string(static_cast<int>(status)));

    ExecOutput out;
    out.output.resize(static_cast<size_t>(ExecFixture::kHidden));
    out.key.resize(f.initial_key.size());
    out.value.resize(f.initial_value.size());
    ggml_backend_tensor_get(outputs.output.tensor, out.output.data(), 0, out.output.size() * sizeof(float));
    ggml_backend_tensor_get(cache_key.tensor, out.key.data(), 0, out.key.size());
    ggml_backend_tensor_get(cache_value.tensor, out.value.data(), 0, out.value.size());
    core::release_backend_graph_resources(backend, graph);
    return out;
}

void test_metal_execution_parity() {
    BackendHandle backend(nullptr);
    try {
        backend.handle = core::init_backend({core::BackendType::Metal, 0, 1});
    } catch (...) {
        backend.handle = nullptr;
    }
    if (backend.handle == nullptr) {
        std::cout << "decoder_offset_views_test: skipping Metal execution parity (Metal backend unavailable)\n";
        return;
    }
    const auto fixture = make_exec_fixture();
    const size_t slot_bytes =
        static_cast<size_t>(ExecFixture::kKvHeads * ExecFixture::kHeadDim * sizeof(ggml_fp16_t));

    for (const bool use_qk_norm : {false, true}) {
        for (const bool after_qkv_projection : {true, false}) {
            const int32_t cache_slot = 2;
            const auto ref = run_metal_tail_case(
                backend.handle, fixture, use_qk_norm, after_qkv_projection,
                DecoderStaticCacheSetRowsMode::Exact, cache_slot);
            const auto opt = run_metal_tail_case(
                backend.handle, fixture, use_qk_norm, after_qkv_projection,
                DecoderStaticCacheSetRowsMode::BackendViewOptimized, cache_slot);

            const std::string label = "Metal qk_norm=" + std::to_string(use_qk_norm) +
                " after_qkv=" + std::to_string(after_qkv_projection);
            require(opt.output.size() == ref.output.size(), label + " output size mismatch");
            for (size_t i = 0; i < opt.output.size(); ++i) {
                require(std::isfinite(opt.output[i]) && opt.output[i] == ref.output[i],
                    label + " output mismatch at " + std::to_string(i) + ": expected " +
                    std::to_string(ref.output[i]) + ", got " + std::to_string(opt.output[i]));
            }
            require(opt.key == ref.key, label + " cache_key byte mismatch vs Exact reference");
            require(opt.value == ref.value, label + " cache_value byte mismatch vs Exact reference");

            const size_t target_off = static_cast<size_t>(cache_slot) * slot_bytes;
            require(std::memcmp(opt.key.data() + target_off, fixture.initial_key.data() + target_off, slot_bytes) != 0,
                label + " target cache_key slot was not updated");
            require(std::memcmp(opt.value.data() + target_off, fixture.initial_value.data() + target_off, slot_bytes) != 0,
                label + " target cache_value slot was not updated");
            for (int64_t s = 0; s < ExecFixture::kCacheSteps; ++s) {
                if (s == cache_slot) {
                    continue;
                }
                const size_t off = static_cast<size_t>(s) * slot_bytes;
                require(std::memcmp(opt.key.data() + off, fixture.initial_key.data() + off, slot_bytes) == 0,
                    label + " untouched cache_key slot modified");
                require(std::memcmp(opt.value.data() + off, fixture.initial_value.data() + off, slot_bytes) == 0,
                    label + " untouched cache_value slot modified");
            }
        }
    }
}

}  // namespace

int main() {
    try {
        test_layout_predicate_and_ensure();
        test_single_row_metal_graph(false, true, GraphKind::Tail);
        test_single_row_metal_graph(true, true, GraphKind::Tail);
        test_single_row_metal_graph(false, false, GraphKind::Tail);
        test_single_row_metal_graph(true, false, GraphKind::Tail);
        test_single_row_metal_graph(true, true, GraphKind::WriteOnly);
        test_non_metal_and_guard_paths_unchanged();
        test_metal_execution_parity();
        std::cout << "decoder_offset_views_test: ok\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "decoder_offset_views_test: failed: " << ex.what() << "\n";
        return 1;
    }
}
