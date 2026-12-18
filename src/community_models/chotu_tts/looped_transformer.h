#pragma once

// Model-local shared math for Chotu's encoder and decoder; not a framework API.
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/feed_forward_modules.h"
#include "engine/framework/modules/weight_binding.h"
#include "engine/framework/modules/positional_modules.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include <cmath>
#include <map>

namespace engine::community_models::chotu_tts::detail {

inline core::TensorValue wrap(ggml_tensor * t, std::initializer_list<int64_t> shape) {
    return core::wrap_tensor(t, core::TensorShape::from_dims(shape));
}
inline modules::LinearWeights load_linear(core::BackendWeightStore & store,
    const assets::TensorSource & source, const std::string & prefix, int in, int out) {
    return modules::binding::linear_from_source(store, source, prefix,
        assets::TensorStorageType::F32, out, in, true);
}
inline ggml_tensor * project(core::ModuleBuildContext & context, ggml_tensor * x,
    const modules::LinearWeights & w, int in, int out, int64_t length) {
    return modules::LinearModule({in, out, true, GGML_PREC_F32})
        .build(context, wrap(x, {1, length, in}), w).tensor;
}

struct LoopWeights {
    modules::NormWeights norm1, norm2;
    modules::LinearWeights qkv, out;
    modules::GatedFeedForwardWeights ffn;
};
inline LoopWeights load_loop(core::BackendWeightStore & store, const assets::TensorSource & source,
    const std::string & prefix, int width) {
    LoopWeights w{};
    w.norm1 = modules::binding::norm_from_source(store, source, prefix + ".norm1", width);
    w.norm2 = modules::binding::norm_from_source(store, source, prefix + ".norm2", width);
    w.qkv = load_linear(store, source, prefix + ".qkv", width, 3 * width);
    w.out = load_linear(store, source, prefix + ".out_proj", width, width);
    w.ffn.up_gate_proj = load_linear(store, source, prefix + ".ffn.w_gate_up", width, 4 * width);
    w.ffn.down_proj = load_linear(store, source, prefix + ".ffn.w_down", 2 * width, width);
    return w;
}
struct LoopInputs {
    ggml_tensor * hidden, * embedding, * sink_k, * sink_v, * old_k, * old_v, * cos, * sin, * mask;
    ggml_tensor * film_scale = nullptr; // Zero-centered gamma. Applied only after norm1.
    ggml_tensor * film_bias = nullptr;
};

inline ggml_tensor * build_loop(core::ModuleBuildContext & context, const LoopWeights & w,
    const LoopInputs & in, int width, float score_scale,
    std::map<std::string, ggml_tensor *> & trace, const std::string & prefix) {
    auto * ctx = context.ggml;
    constexpr int heads = 4;
    const int dim = width / heads;
    const int64_t length = in.hidden->ne[1];
    const int64_t all = in.sink_k->ne[1] + in.old_k->ne[1] + length;
    const auto norm = [&](ggml_tensor * v, const modules::NormWeights & weights) {
        return modules::LayerNormModule({width, 1.0e-5F}).build(context,
            wrap(v, {1, length, width}), weights).tensor;
    };
    auto * normalized = norm(ggml_add(ctx, in.hidden, in.embedding), w.norm1);
    trace[prefix + "norm1"] = normalized;
    if (in.film_scale) {
        normalized = modules::AdaptiveLayerNormModule({width, 1.0e-5F, modules::AdaptiveLayerNormMode::Affine})
            .build(context, wrap(normalized, {1, length, width}),
                modules::AdaptiveLayerNormParameters{wrap(in.film_bias, {1, 1, width}),
                    wrap(in.film_scale, {1, 1, width})}).tensor;
        trace[prefix + "conditioned"] = normalized;
    }
    // Own the trace storage rather than LinearModule's final reshape view.
    auto * qkv = ggml_cont(ctx, project(context, normalized, w.qkv, width, 3 * width, length));
    trace[prefix + "qkv"] = qkv;
    const auto split = [&](int part) {
        auto * v = ggml_cont(ctx, ggml_view_2d(ctx, qkv, width, length, qkv->nb[1], part * width * sizeof(float)));
        v = ggml_reshape_3d(ctx, v, dim, heads, length);
        return ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
    };
    const auto rotate = [&](ggml_tensor * v) {
        // SplitRoPE broadcasts its batch axis. Treat independent heads as batches
        // so the shared position table need not be materialized once per head.
        auto * batched = ggml_reshape_4d(ctx, v, dim, length, 1, heads);
        auto rotated = modules::SplitRoPEModule({dim}).build(context, wrap(batched, {heads, 1, length, dim}),
            wrap(in.cos, {1, 1, length, dim / 2}), wrap(in.sin, {1, 1, length, dim / 2})).tensor;
        // K is read back as persistent state after graph execution; own storage
        // rather than marking only a reshape view as a graph output.
        return ggml_cont(ctx, ggml_reshape_3d(ctx, rotated, dim, length, heads));
    };
    auto * q = rotate(split(0));
    auto * k = rotate(split(1));
    auto * v = split(2);
    trace[prefix + "q_rot"] = q;
    trace[prefix + "k_rot"] = k;
    trace[prefix + "v"] = v;
    auto * denominator = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, v)), 1.0e-12F, INFINITY));
    auto * vn = ggml_div(ctx, v, denominator);
    auto * keys = ggml_concat(ctx, ggml_concat(ctx, in.sink_k, in.old_k, 1), k, 1);
    auto * values = ggml_concat(ctx, ggml_concat(ctx, in.sink_v, in.old_v, 1), v, 1);
    modules::ScaledDotProductAttentionConfig attention_config;
    attention_config.head_dim = dim;
    attention_config.scale = score_scale;
    auto attention = modules::ScaledDotProductAttentionModule(attention_config).build(context,
        wrap(q, {1, heads, length, dim}), wrap(keys, {1, heads, all, dim}),
        wrap(values, {1, heads, all, dim}), wrap(in.mask, {1, 1, length, all}));
    auto * a = ggml_cont(ctx, ggml_permute(ctx, attention.tensor, 0, 2, 1, 3));
    a = ggml_sub(ctx, a, ggml_mul(ctx, vn, ggml_sum_rows(ctx, ggml_mul(ctx, a, vn))));
    trace[prefix + "attention"] = a;
    auto * merged = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, a, 0, 2, 1, 3)), width, length);
    auto * residual = ggml_add(ctx, in.hidden, project(context, merged, w.out, width, width, length));
    modules::GatedFeedForwardConfig config;
    config.hidden_size = width;
    config.intermediate_size = 2 * width;
    config.use_bias = true;
    config.activation = modules::GatedFeedForwardActivation::Silu;
    config.packed_gate_first = true;
    config.projection_precision = GGML_PREC_F32;
    auto ffn = modules::GatedFeedForwardModule(config).build(context,
        wrap(norm(residual, w.norm2), {1, length, width}), w.ffn);
    auto * output = ggml_add(ctx, residual, ffn.tensor);
    trace[prefix + "output"] = output;
    return output;
}
} // namespace engine::community_models::chotu_tts::detail
