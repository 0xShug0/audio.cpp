#include "engine/community_models/pokka_tts/flow_lm.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/conditioning_modules.h"
#include "engine/framework/modules/feed_forward_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/positional_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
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
    modules::NormWeights norm1, norm1_post, norm2, norm2_post, q_norm, k_norm;
    modules::LinearWeights in_proj, out_proj;  // in_proj rows: [Q | gate | K | V]
    modules::GatedFeedForwardWeights ffn;      // packed linear1 rows: [gate | up]
    std::optional<TensorValue> v_res_logit;    // layers > 0
};

struct Weights {
    std::shared_ptr<core::BackendWeightStore> store;
    std::vector<LayerWeights> layers;
    modules::LinearWeights input_linear, out_eos;
    modules::NormWeights out_norm;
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
    const auto f32 = assets::TensorStorageType::F32;
    for (int64_t i = 0; i < a.layers; ++i) {
        const std::string p = "layers." + std::to_string(i);
        LayerWeights layer;
        layer.norm1 = binding::norm_weight_from_source(store, source, p + ".norm1", a.d_model);
        layer.norm1_post = binding::norm_weight_from_source(store, source, p + ".norm1_post", a.d_model);
        layer.norm2 = binding::norm_weight_from_source(store, source, p + ".norm2", a.d_model);
        layer.norm2_post = binding::norm_weight_from_source(store, source, p + ".norm2_post", a.d_model);
        layer.in_proj = binding::linear_from_source(store, source, p + ".attn.in_proj", storage,
            2 * a.d_model + 2 * kv, a.d_model, false);
        layer.out_proj = binding::linear_from_source(store, source, p + ".attn.out_proj", storage, a.d_model, a.d_model, false);
        layer.q_norm = binding::norm_weight_from_source(store, source, p + ".attn.q_norm", a.head_dim);
        layer.k_norm = binding::norm_weight_from_source(store, source, p + ".attn.k_norm", a.head_dim);
        if (i > 0) layer.v_res_logit = store.load_f32_tensor(source, p + ".attn.v_res_logit", {a.kv_heads});
        layer.ffn.up_gate_proj = binding::linear_from_source(store, source, p + ".ffn.linear1", storage,
            2 * a.ff_dim, a.d_model, false);
        layer.ffn.down_proj = binding::linear_from_source(store, source, p + ".ffn.linear2", storage, a.d_model, a.ff_dim, false);
        out.layers.push_back(std::move(layer));
    }
    out.input_linear = binding::linear_from_source(store, source, "input_linear", f32, a.d_model, a.latent_dim, false);
    out.out_norm = binding::norm_weight_from_source(store, source, "out_norm", a.d_model);
    out.out_eos = binding::linear_from_source(store, source, "out_eos", f32, 1, a.d_model, true);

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

TensorValue wrap(ggml_tensor * tensor, std::initializer_list<int64_t> dims) {
    return core::wrap_tensor(tensor, TensorShape::from_dims(dims));
}

modules::RMSNormModule rms_norm(int64_t width, float eps) {
    return modules::RMSNormModule({width, eps, true, false});
}

// Weight projections accumulate in F32, also for F16/Q8_0 weights on backends
// that would otherwise accumulate in F16.
modules::LinearModule linear(int64_t in, int64_t out, bool bias = false) {
    return modules::LinearModule({in, out, bias, GGML_PREC_F32});
}

// linear1 rows are [gate | up]: silu(gate) * up, as ggml_swiglu over the packed output.
modules::GatedFeedForwardModule swiglu_ffn(const ArchConfig & a) {
    modules::GatedFeedForwardConfig config;
    config.hidden_size = a.d_model;
    config.intermediate_size = a.ff_dim;
    config.use_bias = false;
    config.activation = modules::GatedFeedForwardActivation::Silu;
    config.projection_precision = GGML_PREC_F32;
    config.packed_gate_first = true;
    config.fused_swiglu = true;
    return modules::GatedFeedForwardModule(config);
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
                build_layers(ctx, assets, weights, prefix_x, prefix_pos, prefix_mask.tensor, graphs.graph());
            }
            step_id = graphs.add_graph("step");
            {
                auto & ctx = graphs.build_context();
                ctx.module_instance_name = "pokka_tts.flow_lm.step";
                for (auto input : {step_prev, step_noise, step_pos, step_mask, start_time, end_time})
                    ggml_set_input(input.tensor);
                auto * g = ctx.ggml;
                auto x = linear(a.latent_dim, a.d_model).build(ctx, step_prev, weights.input_linear);
                x = build_layers(ctx, assets, weights, x, step_pos, step_mask.tensor, graphs.graph(step_id));
                const auto condition = rms_norm(a.d_model, a.norm_eps).build(ctx, x, weights.out_norm);
                const auto eos = modules::LinearModule({a.d_model, 1, true}).build(ctx, condition, weights.out_eos);
                const auto velocity = modules::TimedConditionedFlowMLPModule({a.latent_dim, a.flow_dim, a.d_model,
                    a.latent_dim, a.flow_depth, a.flow_eps, true, modules::TimestepEmbeddingNorm::VarianceRms})
                    .build(ctx, condition, start_time, end_time, step_noise, weights.flow);
                // The only readback per frame: next latent and EOS logit, latent_dim + 1 values.
                auto * next = ggml_add(g, step_noise.tensor, velocity.tensor);
                step_out = ggml_concat(g, next, eos.tensor, 0);
                ggml_set_output(step_out);
                ggml_build_forward_expand(graphs.graph(step_id), step_out);
            }
            graphs.allocate();
        }

        ~Graphs() { ggml_backend_synchronize(graphs.execution().backend()); }

        // x: [rows, d]. Writes every layer's K/V for these rows into the cache at
        // the given positions and returns the final residual stream.
        TensorValue build_layers(core::ModuleBuildContext & ctx, const PokkaAssets & assets, const Weights & weights,
                                 TensorValue x, const TensorValue & positions, ggml_tensor * mask, ggml_cgraph * graph) {
            const auto & a = assets.arch;
            auto * g = ctx.ggml;
            const int64_t rows = x.shape.dims[0];
            const int64_t kv = a.kv_heads * a.head_dim;
            const float scale = 1.0F / std::sqrt(static_cast<float>(a.head_dim));
            const auto norm = rms_norm(a.d_model, a.norm_eps);
            const auto head_norm = rms_norm(a.head_dim, a.norm_eps);
            const auto in_proj = linear(a.d_model, 2 * a.d_model + 2 * kv);
            const auto out_proj = linear(a.d_model, a.d_model);
            const auto ffn = swiglu_ffn(a);
            // Upstream pairs adjacent channels over the full head width: ggml's NORMAL mode.
            const modules::RoPEModule rope({a.head_dim, GGML_ROPE_TYPE_NORMAL, a.rope_theta});
            const auto columns = [&](const TensorValue & packed, int64_t offset, int64_t width) {
                return modules::SliceModule({1, offset, width}).build(ctx, packed);
            };
            // [rows, n * head_dim] -> [1, rows, n, head_dim]: RoPEModule rotates dimension 1 by position.
            const auto split_heads = [&](const TensorValue & value, int64_t n) {
                return wrap(ggml_reshape_4d(g, ggml_cont(g, value.tensor), a.head_dim, n, rows, 1), {1, rows, n, a.head_dim});
            };
            ggml_tensor * v0 = nullptr;
            for (int64_t layer = 0; layer < a.layers; ++layer) {
                const auto & w = weights.layers[static_cast<size_t>(layer)];
                const auto packed = in_proj.build(ctx, norm.build(ctx, x, w.norm1), w.in_proj);
                auto q = split_heads(columns(packed, 0, a.d_model), a.heads);
                auto * gate = ggml_cont(g, columns(packed, a.d_model, a.d_model).tensor);
                auto k = split_heads(columns(packed, 2 * a.d_model, kv), a.kv_heads);
                auto * v = split_heads(columns(packed, 2 * a.d_model + kv, kv), a.kv_heads).tensor;
                if (layer == 0) {
                    v0 = v;
                } else {
                    // v = (1 - s) v + s v0, s = sigmoid(logit) per KV head, v0 = layer-0 V of the same row.
                    auto * logit = ggml_reshape_3d(g, w.v_res_logit->tensor, 1, a.kv_heads, 1);
                    v = ggml_add(g, ggml_mul(g, v, ggml_sigmoid(g, ggml_neg(g, logit))),
                                    ggml_mul(g, v0, ggml_sigmoid(g, logit)));
                }
                q = rope.build(ctx, head_norm.build(ctx, q, w.q_norm), positions);
                k = rope.build(ctx, head_norm.build(ctx, k, w.k_norm), positions);
                const auto & key_cache = keys[static_cast<size_t>(layer)];
                const auto & value_cache = values[static_cast<size_t>(layer)];
                auto * k_all = ggml_set_rows(g, ggml_reshape_2d(g, key_cache.tensor, kv, capacity),
                                             ggml_reshape_2d(g, k.tensor, kv, rows), positions.tensor);
                auto * v_all = ggml_set_rows(g, ggml_reshape_2d(g, value_cache.tensor, kv, capacity),
                                             ggml_reshape_2d(g, v, kv, rows), positions.tensor);
                ggml_build_forward_expand(graph, k_all);
                ggml_build_forward_expand(graph, v_all);
                // Prefix-LM attention over the cache: bidirectional inside the prefix, causal after it,
                // through the mask. Grouped-query: q head h reads KV head h / (heads / kv_heads), as
                // ggml's mul_mat broadcast does over dim 2.
                auto * kh = ggml_permute(g, ggml_reshape_3d(g, k_all, a.head_dim, a.kv_heads, capacity), 0, 2, 1, 3);
                auto * vt = ggml_cont(g, ggml_permute(g, ggml_reshape_3d(g, v_all, a.head_dim, a.kv_heads, capacity),
                                                      1, 2, 0, 3));  // [capacity, head_dim, kv_heads]
                auto * qh = ggml_permute(g, ggml_reshape_3d(g, q.tensor, a.head_dim, a.heads, rows), 0, 2, 1, 3);
                auto * scores = ggml_mul_mat(g, kh, qh);        // [capacity, rows, heads]
                ggml_mul_mat_set_prec(scores, GGML_PREC_F32);
                auto * probs = ggml_soft_max_ext(g, scores, mask, scale, 0.0F);
                auto * context = ggml_mul_mat(g, vt, probs);    // [head_dim, rows, heads]
                ggml_mul_mat_set_prec(context, GGML_PREC_F32);
                context = ggml_cont(g, ggml_permute(g, context, 0, 2, 1, 3));
                context = ggml_mul(g, ggml_reshape_2d(g, context, a.d_model, rows), ggml_sigmoid(g, gate));
                const auto attn = norm.build(ctx, out_proj.build(ctx, wrap(context, {rows, a.d_model}), w.out_proj),
                                             w.norm1_post);
                x = wrap(ggml_add(g, x.tensor, attn.tensor), {rows, a.d_model});
                const auto ff = norm.build(ctx, ffn.build(ctx, norm.build(ctx, x, w.norm2), w.ffn), w.norm2_post);
                x = wrap(ggml_add(g, x.tensor, ff.tensor), {rows, a.d_model});
            }
            return x;
        }
    };

    std::unique_ptr<Graphs> graphs;
    int64_t prefix = 0;
    int64_t position = 0;
    size_t rebuilds = 0;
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

    VoiceConditioning prepare_voice(const std::vector<float> & voice) const {
        const auto & a = assets->arch;
        if (voice.empty() || voice.size() % static_cast<size_t>(a.latent_dim) != 0)
            throw std::invalid_argument("pokka_tts voice latents must be [frames, latent_dim]");
        const int64_t frames = static_cast<int64_t>(voice.size()) / a.latent_dim;
        VoiceConditioning out;
        out.rows = 1 + frames;
        out.values.resize(static_cast<size_t>(out.rows * a.d_model));
        std::copy(bos_before_voice.begin(), bos_before_voice.end(), out.values.begin());
        // speaker_proj has no bias: row = W latent, once per voice.
        for (int64_t f = 0; f < frames; ++f) {
            float * row = out.values.data() + (1 + f) * a.d_model;
            const float * latent = voice.data() + f * a.latent_dim;
            for (int64_t o = 0; o < a.d_model; ++o) {
                const float * w = speaker_proj.data() + o * a.latent_dim;
                float acc = 0.0F;
                for (int64_t i = 0; i < a.latent_dim; ++i) acc += w[i] * latent[i];
                row[o] = acc;
            }
        }
        return out;
    }

    void prefill(const std::vector<int32_t> & tokens, const VoiceConditioning & voice, int64_t max_steps) {
        const auto & a = assets->arch;
        if (voice.rows < 1 || voice.values.size() != static_cast<size_t>(voice.rows * a.d_model))
            throw std::invalid_argument("pokka_tts voice conditioning must be [rows, d_model]");
        const int64_t rows = voice.rows + static_cast<int64_t>(tokens.size());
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

        // Prefix rows [voice | text]; padding rows stay zero so their K/V are finite.
        std::vector<float> x(static_cast<size_t>(pc * a.d_model), 0.0F);
        std::copy(voice.values.begin(), voice.values.end(), x.begin());
        for (size_t t = 0; t < tokens.size(); ++t) {
            // Upstream clamps ids to the last embedding row.
            const int64_t id = std::clamp<int64_t>(tokens[t], 0, a.vocab_rows - 1);
            std::copy_n(embed.data() + id * a.d_model, a.d_model,
                        x.data() + (voice.rows + static_cast<int64_t>(t)) * a.d_model);
        }
        std::vector<int32_t> positions(static_cast<size_t>(pc));
        for (int64_t i = 0; i < pc; ++i) positions[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        // Every prefix row (padding included) attends to all real prefix rows.
        std::vector<float> mask(static_cast<size_t>(pc * gr.capacity), -std::numeric_limits<float>::infinity());
        for (int64_t r = 0; r < pc; ++r) std::fill_n(mask.begin() + r * gr.capacity, rows, 0.0F);
        core::write_tensor_f32(gr.prefix_x, x);
        core::write_tensor_i32(gr.prefix_pos, positions);
        core::write_tensor_f32(gr.prefix_mask, mask);
        // Generated frames see the prefix; step() opens one more cache row per frame.
        mask.resize(static_cast<size_t>(gr.capacity));
        core::write_tensor_f32(gr.step_mask, mask);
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
        const float open = 0.0F;
        core::write_tensor_f32_slice(gr.step_mask, static_cast<size_t>(position), &open, 1);
        gr.graphs.compute(gr.step_id);
        ++position;
        core::read_tensor_f32_into(gr.step_out, scratch);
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

VoiceConditioning FlowLm::prepare_voice(const std::vector<float> & voice_latents) const {
    return impl_->prepare_voice(voice_latents);
}

void FlowLm::prefill(const std::vector<int32_t> & tokens, const VoiceConditioning & voice, int64_t max_steps) {
    impl_->prefill(tokens, voice, max_steps);
}

FlowStep FlowLm::step(const float * previous, const std::vector<float> & noise) { return impl_->step(previous, noise); }

int64_t FlowLm::prefix_rows() const noexcept { return impl_->prefix; }
size_t FlowLm::graph_rebuilds() const noexcept { return impl_->rebuilds; }

}  // namespace engine::community_models::pokka_tts
