#include "engine/community_models/pokka_tts/flow_lm.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/conditioning_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::community_models::pokka_tts {
namespace {

using core::TensorShape;
using core::TensorValue;
namespace binding = modules::binding;

constexpr size_t kGraphNodes = 16384;
constexpr int64_t kPrefixBucket = 64;
constexpr int64_t kCacheBucket = 256;

struct LayerWeights {
    TensorValue norm1, norm1_post, norm2, norm2_post;
    TensorValue in_proj, out_proj, q_norm, k_norm, linear1, linear2;
    std::optional<TensorValue> v_res_logit;  // layers > 0
};

struct Weights {
    std::shared_ptr<core::BackendWeightStore> store;
    std::vector<LayerWeights> layers;
    TensorValue input_linear, out_norm;
    modules::LinearWeights out_eos;
    modules::TimedConditionedFlowMLPWeights flow;
};

modules::TimestepEmbeddingWeights load_time_embedding(core::BackendWeightStore & store,
    const assets::TensorSource & source, const std::string & prefix, assets::TensorStorageType storage) {
    return {binding::f32_tensor_from_named_source(store, source, prefix + ".freqs"),
            binding::linear_from_named_source(store, source, prefix + ".mlp.0.weight", prefix + ".mlp.0.bias", storage),
            binding::linear_from_named_source(store, source, prefix + ".mlp.2.weight", prefix + ".mlp.2.bias", storage),
            binding::f32_tensor_from_named_source(store, source, prefix + ".mlp.3.alpha")};
}

Weights load_weights(const PokkaAssets & assets, core::ExecutionContext & execution, assets::TensorStorageType storage) {
    const auto & a = assets.arch;
    const auto & source = *assets.backbone_weights;
    Weights out;
    out.store = std::make_shared<core::BackendWeightStore>(execution.backend(), execution.backend_type(),
        "pokka_tts.flow_lm.weights", 8ull * 1024ull * 1024ull);
    auto & store = *out.store;
    const int64_t kv = a.kv_heads * a.head_dim;
    for (int64_t i = 0; i < a.layers; ++i) {
        const std::string p = "layers." + std::to_string(i);
        LayerWeights layer;
        layer.norm1 = store.load_f32_tensor(source, p + ".norm1.weight", {a.d_model});
        layer.norm1_post = store.load_f32_tensor(source, p + ".norm1_post.weight", {a.d_model});
        layer.norm2 = store.load_f32_tensor(source, p + ".norm2.weight", {a.d_model});
        layer.norm2_post = store.load_f32_tensor(source, p + ".norm2_post.weight", {a.d_model});
        layer.in_proj = store.load_tensor(source, p + ".attn.in_proj.weight", storage, {2 * a.d_model + 2 * kv, a.d_model});
        layer.out_proj = store.load_tensor(source, p + ".attn.out_proj.weight", storage, {a.d_model, a.d_model});
        layer.q_norm = store.load_f32_tensor(source, p + ".attn.q_norm.weight", {a.head_dim});
        layer.k_norm = store.load_f32_tensor(source, p + ".attn.k_norm.weight", {a.head_dim});
        if (i > 0) layer.v_res_logit = store.load_f32_tensor(source, p + ".attn.v_res_logit", {a.kv_heads});
        layer.linear1 = store.load_tensor(source, p + ".ffn.linear1.weight", storage, {2 * a.ff_dim, a.d_model});
        layer.linear2 = store.load_tensor(source, p + ".ffn.linear2.weight", storage, {a.d_model, a.ff_dim});
        out.layers.push_back(std::move(layer));
    }
    out.input_linear = store.load_f32_tensor(source, "input_linear.weight", {a.d_model, a.latent_dim});
    out.out_norm = store.load_f32_tensor(source, "out_norm.weight", {a.d_model});
    out.out_eos = binding::linear_from_source(store, source, "out_eos", assets::TensorStorageType::F32, 1, a.d_model, true);

    auto & flow = out.flow;
    flow.start_time_embedding = load_time_embedding(store, source, "flow.time_embed.0", storage);
    flow.end_time_embedding = load_time_embedding(store, source, "flow.time_embed.1", storage);
    flow.input_projection = binding::linear_from_named_source(store, source, "flow.input_proj.weight",
        "flow.input_proj.bias", storage);
    flow.condition_projection = binding::linear_from_named_source(store, source, "flow.cond_embed.weight",
        "flow.cond_embed.bias", storage);
    for (int64_t i = 0; i < a.flow_depth; ++i) {
        const std::string p = "flow.res_blocks." + std::to_string(i);
        flow.residual_layers.push_back(modules::AdaLNResidualMLPWeights{
            binding::norm_from_named_source(store, source, p + ".in_ln.weight", p + ".in_ln.bias"),
            modules::AdaLNModulationWeights{binding::linear_from_named_source(store, source,
                p + ".adaLN_modulation.1.weight", p + ".adaLN_modulation.1.bias", storage)},
            binding::linear_from_named_source(store, source, p + ".mlp.0.weight", p + ".mlp.0.bias", storage),
            binding::linear_from_named_source(store, source, p + ".mlp.2.weight", p + ".mlp.2.bias", storage),
        });
    }
    flow.output_projection = modules::FinalAdaLNProjectionWeights{
        modules::AdaLNModulationWeights{binding::linear_from_named_source(store, source,
            "flow.final_layer.adaLN_modulation.1.weight", "flow.final_layer.adaLN_modulation.1.bias", storage)},
        binding::linear_from_named_source(store, source, "flow.final_layer.linear.weight",
            "flow.final_layer.linear.bias", storage),
    };
    store.upload();
    return out;
}

// F32 accumulation for F16/Q8_0 weights on backends that would otherwise accumulate in F16.
ggml_tensor * matmul(ggml_context * g, ggml_tensor * w, ggml_tensor * x) {
    auto * out = ggml_mul_mat(g, w, x);
    ggml_mul_mat_set_prec(out, GGML_PREC_F32);
    return out;
}

ggml_tensor * rms_norm(ggml_context * g, ggml_tensor * x, const TensorValue & weight, float eps) {
    return ggml_mul(g, ggml_rms_norm(g, x, eps), weight.tensor);
}

// Columns [offset, offset + width) of a [rows, columns] matrix, made contiguous.
ggml_tensor * columns(ggml_context * g, ggml_tensor * x, int64_t offset, int64_t width) {
    return ggml_cont(g, ggml_view_2d(g, x, width, x->ne[1], x->nb[1], static_cast<size_t>(offset) * ggml_element_size(x)));
}

}  // namespace

struct FlowLm::Impl {
    std::shared_ptr<const PokkaAssets> assets;
    core::ExecutionContext & execution;
    Weights weights;
    // Host copies for prefix assembly; upstream also builds the prefix on the CPU.
    std::vector<float> embed;            // [vocab_rows, d] rounded to F16 in the package
    std::vector<float> speaker_proj;     // [d, latent]
    std::vector<float> bos_before_voice; // [d]
    std::vector<float> bos_latent;       // [latent]

    struct Graphs {
        int64_t prefix_capacity = 0;
        int64_t capacity = 0;
        core::PreparedGraph graphs;
        core::PreparedGraph::GraphId step_id = 0;
        std::vector<TensorValue> keys, values;
        TensorValue prefix_x, prefix_pos, prefix_mask;
        TensorValue step_prev, step_noise, step_pos, step_mask, start_time, end_time;
        ggml_tensor * step_out = nullptr;
        ggml_tensor * step_hidden = nullptr;

        Graphs(core::ExecutionContext & execution, const PokkaAssets & assets, const Weights & weights,
               int64_t prefix_rows, int64_t capacity_rows)
            : prefix_capacity(prefix_rows), capacity(capacity_rows),
              graphs(execution, {"pokka_tts.flow_lm", 64 * 1024 * 1024, kGraphNodes, 1024 * 1024}) {
            const auto & a = assets.arch;
            auto & state = graphs.persistent_build_context();
            for (int64_t layer = 0; layer < a.layers; ++layer) {
                keys.push_back(core::make_tensor(state, GGML_TYPE_F32, TensorShape::from_dims({capacity, a.kv_heads, a.head_dim})));
                values.push_back(core::make_tensor(state, GGML_TYPE_F32, TensorShape::from_dims({capacity, a.kv_heads, a.head_dim})));
            }
            prefix_x = core::make_tensor(state, GGML_TYPE_F32, TensorShape::from_dims({prefix_capacity, a.d_model}));
            prefix_pos = core::make_tensor(state, GGML_TYPE_I32, TensorShape::from_dims({prefix_capacity}));
            prefix_mask = core::make_tensor(state, GGML_TYPE_F32, TensorShape::from_dims({prefix_capacity, capacity}));
            step_prev = core::make_tensor(state, GGML_TYPE_F32, TensorShape::from_dims({1, a.latent_dim}));
            step_noise = core::make_tensor(state, GGML_TYPE_F32, TensorShape::from_dims({1, a.latent_dim}));
            step_pos = core::make_tensor(state, GGML_TYPE_I32, TensorShape::from_dims({1}));
            step_mask = core::make_tensor(state, GGML_TYPE_F32, TensorShape::from_dims({1, capacity}));
            start_time = core::make_tensor(state, GGML_TYPE_F32, TensorShape::from_dims({1, 1}));
            end_time = core::make_tensor(state, GGML_TYPE_F32, TensorShape::from_dims({1, 1}));
            graphs.allocate_persistent();
            // Unwritten cache rows are masked, but they must hold finite values.
            const std::vector<float> zeros(static_cast<size_t>(capacity * a.kv_heads * a.head_dim), 0.0F);
            for (int64_t layer = 0; layer < a.layers; ++layer) {
                core::write_tensor_f32(keys[static_cast<size_t>(layer)], zeros);
                core::write_tensor_f32(values[static_cast<size_t>(layer)], zeros);
            }
            core::write_tensor_f32(start_time, std::vector<float>{0.0F});
            core::write_tensor_f32(end_time, std::vector<float>{1.0F});

            {
                auto & ctx = graphs.build_context();
                ctx.module_instance_name = "pokka_tts.flow_lm.prefill";
                for (auto input : {prefix_x, prefix_pos, prefix_mask}) ggml_set_input(input.tensor);
                // The last layer's attention and FFN outputs are unused in the prefix: only
                // the cache writes are expanded, so ggml drops the rest of that layer.
                build_layers(ctx, assets, weights, prefix_x.tensor, prefix_pos.tensor, prefix_mask.tensor, graphs.graph());
            }
            step_id = graphs.add_graph("step");
            {
                auto & ctx = graphs.build_context();
                ctx.module_instance_name = "pokka_tts.flow_lm.step";
                for (auto input : {step_prev, step_noise, step_pos, step_mask, start_time, end_time})
                    ggml_set_input(input.tensor);
                auto * g = ctx.ggml;
                auto * x = matmul(g, weights.input_linear.tensor, step_prev.tensor);
                x = build_layers(ctx, assets, weights, x, step_pos.tensor, step_mask.tensor, graphs.graph(step_id));
                auto * z = rms_norm(g, x, weights.out_norm, a.norm_eps);
                const auto condition = core::wrap_tensor(z, TensorShape::from_dims({1, a.d_model}));
                const auto eos = modules::LinearModule({a.d_model, 1, true}).build(ctx, condition, weights.out_eos);
                const auto velocity = modules::TimedConditionedFlowMLPModule({a.latent_dim, a.flow_dim, a.d_model,
                    a.latent_dim, a.flow_depth, a.flow_eps, true, modules::TimestepEmbeddingNorm::VarianceRms})
                    .build(ctx, condition, start_time, end_time, step_noise, weights.flow);
                auto * next = ggml_add(g, step_noise.tensor, velocity.tensor);
                step_out = ggml_concat(g, next, eos.tensor, 0);
                step_hidden = z;
                ggml_set_output(step_out);
                ggml_set_output(step_hidden);
                ggml_build_forward_expand(graphs.graph(step_id), step_out);
                ggml_build_forward_expand(graphs.graph(step_id), step_hidden);
            }
            graphs.allocate();
        }

        ~Graphs() { ggml_backend_synchronize(graphs.execution().backend()); }

        // x: [d, rows]. Writes every layer's K/V for these rows into the cache at
        // the given positions and returns the final residual stream.
        ggml_tensor * build_layers(core::ModuleBuildContext & ctx, const PokkaAssets & assets, const Weights & weights,
                                   ggml_tensor * x, ggml_tensor * positions, ggml_tensor * mask, ggml_cgraph * graph) {
            const auto & a = assets.arch;
            auto * g = ctx.ggml;
            const int64_t rows = x->ne[1];
            const int64_t kv = a.kv_heads * a.head_dim;
            const float scale = 1.0F / std::sqrt(static_cast<float>(a.head_dim));
            ggml_tensor * v0 = nullptr;
            for (int64_t layer = 0; layer < a.layers; ++layer) {
                const auto & w = weights.layers[static_cast<size_t>(layer)];
                auto * h = rms_norm(g, x, w.norm1, a.norm_eps);
                auto * packed = matmul(g, w.in_proj.tensor, h);  // [Q | gate | K | V] per row
                auto * q = ggml_reshape_3d(g, columns(g, packed, 0, a.d_model), a.head_dim, a.heads, rows);
                auto * gate = columns(g, packed, a.d_model, a.d_model);
                auto * k = ggml_reshape_3d(g, columns(g, packed, 2 * a.d_model, kv), a.head_dim, a.kv_heads, rows);
                auto * v = ggml_reshape_3d(g, columns(g, packed, 2 * a.d_model + kv, kv), a.head_dim, a.kv_heads, rows);
                if (layer == 0) {
                    v0 = v;
                } else {
                    // v = (1 - s) v + s v0, s = sigmoid(logit) per KV head, v0 = layer-0 V of the same row.
                    auto * logit = ggml_reshape_3d(g, w.v_res_logit->tensor, 1, a.kv_heads, 1);
                    v = ggml_add(g, ggml_mul(g, v, ggml_sigmoid(g, ggml_neg(g, logit))),
                                    ggml_mul(g, v0, ggml_sigmoid(g, logit)));
                }
                q = rms_norm(g, q, w.q_norm, a.norm_eps);
                k = rms_norm(g, k, w.k_norm, a.norm_eps);
                // Upstream pairs adjacent channels over the full head width: ggml's NORMAL mode.
                q = ggml_rope_ext(g, q, positions, nullptr, static_cast<int>(a.head_dim), GGML_ROPE_TYPE_NORMAL, 0,
                                  a.rope_theta, 1.0F, 0.0F, 1.0F, 0.0F, 0.0F);
                k = ggml_rope_ext(g, k, positions, nullptr, static_cast<int>(a.head_dim), GGML_ROPE_TYPE_NORMAL, 0,
                                  a.rope_theta, 1.0F, 0.0F, 1.0F, 0.0F, 0.0F);
                const auto & key_cache = keys[static_cast<size_t>(layer)];
                const auto & value_cache = values[static_cast<size_t>(layer)];
                auto * k_all = ggml_set_rows(g, ggml_reshape_2d(g, key_cache.tensor, kv, capacity),
                                             ggml_reshape_2d(g, ggml_cont(g, k), kv, rows), positions);
                auto * v_all = ggml_set_rows(g, ggml_reshape_2d(g, value_cache.tensor, kv, capacity),
                                             ggml_reshape_2d(g, ggml_cont(g, v), kv, rows), positions);
                ggml_build_forward_expand(graph, k_all);
                ggml_build_forward_expand(graph, v_all);
                // Grouped-query attention: q head h reads KV head h / (heads / kv_heads), as
                // ggml's mul_mat broadcast does over dim 2.
                auto * kh = ggml_permute(g, ggml_reshape_3d(g, k_all, a.head_dim, a.kv_heads, capacity), 0, 2, 1, 3);
                auto * vt = ggml_cont(g, ggml_permute(g, ggml_reshape_3d(g, v_all, a.head_dim, a.kv_heads, capacity),
                                                      1, 2, 0, 3));  // [capacity, head_dim, kv_heads]
                auto * qh = ggml_permute(g, q, 0, 2, 1, 3);           // [head_dim, rows, heads]
                auto * scores = matmul(g, kh, qh);              // [capacity, rows, heads]
                auto * probs = ggml_soft_max_ext(g, scores, mask, scale, 0.0F);
                auto * context = matmul(g, vt, probs);          // [head_dim, rows, heads]
                context = ggml_cont(g, ggml_permute(g, context, 0, 2, 1, 3));
                context = ggml_reshape_2d(g, context, a.d_model, rows);
                context = ggml_mul(g, context, ggml_sigmoid(g, gate));
                auto * attn = rms_norm(g, matmul(g, w.out_proj.tensor, context), w.norm1_post, a.norm_eps);
                x = ggml_add(g, x, attn);
                auto * ff = ggml_swiglu(g, matmul(g, w.linear1.tensor, rms_norm(g, x, w.norm2, a.norm_eps)));
                ff = rms_norm(g, matmul(g, w.linear2.tensor, ff), w.norm2_post, a.norm_eps);
                x = ggml_add(g, x, ff);
            }
            return x;
        }
    };

    std::unique_ptr<Graphs> graphs;
    int64_t prefix = 0;
    int64_t position = 0;
    size_t rebuilds = 0;
    std::vector<float> hidden;
    std::vector<float> scratch;

    Impl(std::shared_ptr<const PokkaAssets> source_assets, core::ExecutionContext & context,
         assets::TensorStorageType storage)
        : assets(std::move(source_assets)), execution(context), weights(load_weights(*assets, context, storage)) {
        const auto & a = assets->arch;
        const auto & source = *assets->backbone_weights;
        embed = source.require_f32("embed.weight", std::vector<int64_t>{a.vocab_rows, a.d_model});
        speaker_proj = source.require_f32("speaker_proj.weight", std::vector<int64_t>{a.d_model, a.latent_dim});
        bos_before_voice = source.require_f32("bos_before_voice", std::vector<int64_t>{1, a.d_model});
        bos_latent = source.require_f32("bos_emb", std::vector<int64_t>{a.latent_dim});
    }

    void prefill(const std::vector<int32_t> & tokens, const std::vector<float> & voice, int64_t max_steps) {
        const auto & a = assets->arch;
        if (voice.size() % static_cast<size_t>(a.latent_dim) != 0)
            throw std::invalid_argument("pokka_tts voice latents must be [frames, latent_dim]");
        const int64_t voice_frames = static_cast<int64_t>(voice.size()) / a.latent_dim;
        const int64_t rows = 1 + voice_frames + static_cast<int64_t>(tokens.size());
        const int64_t prefix_capacity = (rows + kPrefixBucket - 1) / kPrefixBucket * kPrefixBucket;
        const int64_t needed = prefix_capacity + std::max<int64_t>(max_steps, 1);
        if (!graphs || graphs->prefix_capacity < prefix_capacity || graphs->capacity < needed) {
            // Grow only: a later, shorter request reuses the larger graphs.
            const int64_t keep_prefix = std::max(prefix_capacity, graphs ? graphs->prefix_capacity : 0);
            const int64_t keep_capacity = std::max((needed + kCacheBucket - 1) / kCacheBucket * kCacheBucket,
                graphs ? graphs->capacity : 0);
            graphs.reset();
            graphs = std::make_unique<Graphs>(execution, *assets, weights, keep_prefix, keep_capacity);
            ++rebuilds;
        }
        auto & gr = *graphs;
        const int64_t pc = gr.prefix_capacity;

        // Prefix rows; padding rows stay zero so their K/V are finite.
        std::vector<float> x(static_cast<size_t>(pc * a.d_model), 0.0F);
        std::copy(bos_before_voice.begin(), bos_before_voice.end(), x.begin());
        for (int64_t f = 0; f < voice_frames; ++f) {
            float * row = x.data() + (1 + f) * a.d_model;
            const float * latent = voice.data() + f * a.latent_dim;
            for (int64_t o = 0; o < a.d_model; ++o) {
                const float * w = speaker_proj.data() + o * a.latent_dim;
                float acc = 0.0F;
                for (int64_t i = 0; i < a.latent_dim; ++i) acc += w[i] * latent[i];
                row[o] = acc;
            }
        }
        for (size_t t = 0; t < tokens.size(); ++t) {
            // Upstream clamps ids to the last embedding row.
            const int64_t id = std::clamp<int64_t>(tokens[t], 0, a.vocab_rows - 1);
            std::copy_n(embed.data() + id * a.d_model, a.d_model,
                        x.data() + (1 + voice_frames + static_cast<int64_t>(t)) * a.d_model);
        }
        std::vector<int32_t> positions(static_cast<size_t>(pc));
        for (int64_t i = 0; i < pc; ++i) positions[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        // Every prefix row (padding included) attends to all real prefix rows.
        std::vector<float> mask(static_cast<size_t>(pc * gr.capacity), -std::numeric_limits<float>::infinity());
        for (int64_t r = 0; r < pc; ++r) std::fill_n(mask.begin() + r * gr.capacity, rows, 0.0F);
        core::write_tensor_f32(gr.prefix_x, x);
        core::write_tensor_i32(gr.prefix_pos, positions);
        core::write_tensor_f32(gr.prefix_mask, mask);
        gr.graphs.compute();
        prefix = rows;
        position = rows;
    }

    FlowStep step(const float * previous, const std::vector<float> & noise) {
        if (!graphs || prefix == 0) throw std::logic_error("pokka_tts FlowLm::step called before prefill");
        const auto & a = assets->arch;
        auto & gr = *graphs;
        if (position >= gr.capacity) throw std::runtime_error("pokka_tts flow LM cache is full");
        if (static_cast<int64_t>(noise.size()) != a.latent_dim)
            throw std::invalid_argument("pokka_tts noise must have latent_dim values");
        core::write_tensor_f32(gr.step_prev, previous ? previous : bos_latent.data(), static_cast<size_t>(a.latent_dim));
        core::write_tensor_f32(gr.step_noise, noise);
        const int32_t pos = static_cast<int32_t>(position);
        core::write_tensor_i32(gr.step_pos, &pos, 1);
        std::vector<float> mask(static_cast<size_t>(gr.capacity), -std::numeric_limits<float>::infinity());
        std::fill_n(mask.begin(), position + 1, 0.0F);
        core::write_tensor_f32(gr.step_mask, mask);
        gr.graphs.compute(gr.step_id);
        ++position;
        core::read_tensor_f32_into(gr.step_out, scratch);
        core::read_tensor_f32_into(gr.step_hidden, hidden);
        FlowStep out;
        out.latent.assign(scratch.begin(), scratch.begin() + a.latent_dim);
        out.eos_logit = scratch[static_cast<size_t>(a.latent_dim)];
        return out;
    }
};

FlowLm::FlowLm(std::shared_ptr<const PokkaAssets> assets, core::ExecutionContext & execution,
               assets::TensorStorageType storage_type)
    : impl_(std::make_unique<Impl>(std::move(assets), execution, storage_type)) {}
FlowLm::~FlowLm() = default;

void FlowLm::prefill(const std::vector<int32_t> & tokens, const std::vector<float> & voice_latents, int64_t max_steps) {
    impl_->prefill(tokens, voice_latents, max_steps);
}

FlowStep FlowLm::step(const float * previous, const std::vector<float> & noise) { return impl_->step(previous, noise); }

const std::vector<float> & FlowLm::last_hidden() const noexcept { return impl_->hidden; }
int64_t FlowLm::prefix_rows() const noexcept { return impl_->prefix; }
size_t FlowLm::graph_rebuilds() const noexcept { return impl_->rebuilds; }

}  // namespace engine::community_models::pokka_tts
