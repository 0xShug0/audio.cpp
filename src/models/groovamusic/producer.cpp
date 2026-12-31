#include "engine/models/groovamusic/producer.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/transformers/causal_decoder_runtime.h"
#include "engine/framework/modules/transformers/dit.h"
#include "engine/framework/modules/weight_binding.h"
#include "engine/framework/sampling/hf_sampler.h"

#include "engine/framework/modules/lookup_modules.h"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace engine::models::groovamusic {
namespace {
using namespace modules;
using core::TensorShape;
using core::TensorValue;
using Vec = std::vector<float>;
constexpr int width = 1536, channels = 64, patch = 4, history = 16;
constexpr int prefix_tokens = 3; // Base LM, residual LM and time
constexpr int tokens = prefix_tokens + history + patch;
constexpr int elements = patch * channels;
// Flow input is packed as two conditional tokens, two zeros, time, history and noise.
constexpr int time_offset = 4 * width;
constexpr int history_offset = time_offset + width;
constexpr int patch_offset = history_offset + history * channels;
constexpr auto native = assets::TensorStorageType::Native;

struct Block {
    NormWeights attention_norm, mlp_norm;
    LinearWeights qkv, out;
    GatedFeedForwardWeights mlp;
};

struct Transformer {
    std::vector<Block> layers;
    NormWeights norm;
};

struct Binding {
    core::BackendWeightStore & store;
    const assets::TensorSource & source;
    assets::TensorStorageType storage;
    LinearWeights linear(const std::string & name, int in, int out, bool bias = true) const {
        return binding::linear_from_source(store, source, name, storage, out, in, bias);
    }
    NormWeights norm(const std::string & name, int d) const {
        return binding::norm_weight_from_source(store, source, name, d);
    }
    Transformer stack(const std::string & name, int count, int d, bool bias) const {
        Transformer w;
        for (int i = 0; i < count; ++i) {
            const auto p = name + ".layers." + std::to_string(i);
            w.layers.push_back({norm(p + ".input_layernorm", d),
                                norm(p + ".post_attention_layernorm", d),
                                linear(p + ".self_attn.qkv_proj", d, 3 * d, bias),
                                linear(p + ".self_attn.o_proj", d, d, false),
                                {{},
                                 {},
                                 linear(p + ".mlp.down_proj", 4 * d, d, false),
                                 linear(p + ".mlp.gate_up_proj", d, 8 * d, false)}});
        }
        w.norm = norm(name + ".norm", d);
        return w;
    }
    CausalDecoderRuntimeWeights language(const std::string & name, int count) const {
        CausalDecoderRuntimeWeights w;
        for (int i = 0; i < count; ++i) {
            const auto p = name + ".layers." + std::to_string(i);
            DecoderLayerWeights l;
            l.input_norm = norm(p + ".input_layernorm", width);
            l.post_norm = norm(p + ".post_attention_layernorm", width);
            auto qkv = linear(p + ".self_attn.qkv_proj", width, 2048);
            l.self_attention.qkv_weight = qkv.weight;
            l.self_attention.qkv_bias = qkv.bias;
            l.self_attention.out_weight = linear(p + ".self_attn.o_proj", width, width, false).weight;
            l.mlp.gate_up_proj = linear(p + ".mlp.gate_up_proj", width, 17920, false);
            l.mlp.down_proj = linear(p + ".mlp.down_proj", 8960, width, false);
            w.stack.layers.push_back(std::move(l));
        }
        w.final_norm = norm(name + ".norm", width);
        return w;
    }
};

CausalDecoderRuntimeConfig language_config(bool residual, bool flash) {
    CausalDecoderRuntimeConfig c;
    c.trace_name = residual ? "groovamusic.residual" : "groovamusic.base";
    c.output_mode = CausalDecoderOutputMode::Hidden;
    c.prefill_graph_arena_bytes = c.decode_graph_arena_bytes = 8 << 20;
    c.decoder.logits_mode = residual ? CausalDecoderLogitsMode::LastStep : CausalDecoderLogitsMode::AllSteps;
    c.decoder.static_cache_type = GGML_TYPE_F16;
    auto & s = c.decoder.stack;
    s.hidden_size = width;
    s.num_attention_heads = 12;
    s.num_key_value_heads = 2;
    s.head_dim = 128;
    s.intermediate_size = 8960;
    s.layers = residual ? 8 : 28;
    s.rms_norm_eps = 1e-6f;
    s.rope_theta = 1e6f;
    if (residual)
        s.position_encoding = DecoderPositionEncoding::None;
    s.qkv_layout = DecoderQKVLayout::PackedQKV;
    s.use_qk_norm = false;
    s.runtime.attention.allow_flash_attention = flash;
    s.runtime.attention.prefill_mode = s.runtime.attention.static_mode =
        flash ? DecoderAttentionMode::FlashGroupedViewKV : DecoderAttentionMode::ManualRepeat;
    s.runtime.static_cache.set_rows_mode = DecoderStaticCacheSetRowsMode::BackendViewOptimized;
    s.runtime.static_cache.update_mode = DecoderStaticCacheUpdateMode::DirectSetRows;
    s.runtime.mlp.mode = DecoderMLPMode::PackedGateUp;
    return c;
}

struct Graph {
    core::PreparedGraph plan;
    ggml_tensor *input = nullptr, *output = nullptr;
    Graph(core::ExecutionContext & e, const char * label, size_t nodes = 256) : plan(e, {label, nodes * 2048, nodes}) {}
    ggml_tensor * begin(int d, int n, ggml_type type = GGML_TYPE_F32) {
        if (input) {
            plan.reset();
            input = output = nullptr;
        }
        input = ggml_new_tensor_2d(plan.build_context().ggml, type, d, n);
        ggml_set_input(input);
        return input;
    }
    void finish(ggml_tensor * y) {
        ggml_set_output(y);
        ggml_build_forward_expand(plan.graph(), y);
        plan.allocate();
        output = y;
    }
    template <class T> Vec run(const std::vector<T> & x) {
        Vec result(ggml_nelements(output));
        run_into(x, result);
        return result;
    }
    template <class T> void run_into(const std::vector<T> & x, Vec & result) {
        if (x.size() * sizeof(T) != ggml_nbytes(input))
            throw std::runtime_error("Invalid GroovaMusic input shape");
        ggml_backend_tensor_set(input, x.data(), 0, ggml_nbytes(input));
        plan.compute();
        core::read_tensor_f32_into(output, result);
    }
    ggml_tensor * project(ggml_tensor * x, const LinearWeights & w) {
        const auto d = w.weight.tensor->ne[0];
        auto value = core::wrap_tensor(x, TensorShape::from_dims({x->ne[2], x->ne[1], d}));
        return LinearModule({d, w.weight.tensor->ne[1], w.bias.has_value()})
            .build(plan.build_context(), value, w)
            .tensor;
    }
};

// The feature encoder and the patch denoiser use the same bidirectional
// transformer. The encoder only consumes CLS. Keep all DiT rows through the
// final MLP to preserve the projection rounding of the full sequence.
ggml_tensor * transform(Graph & g, ggml_tensor * x, const Transformer & weights, core::AttentionPreference attention,
                        int masked_layers = 0, TensorValue mask = {}) {
    const bool encoder = !mask.valid();
    auto & c = g.plan.build_context();
    auto * ctx = c.ggml;
    const auto d = x->ne[0], n = x->ne[1], b = x->ne[2], h = d / 16;
    const auto positions = core::wrap_tensor(ggml_cast(ctx, ggml_arange(ctx, 0, n, 1), GGML_TYPE_I32),
                                             TensorShape::from_dims({n}), GGML_TYPE_I32);
    RMSNormModule norm({d, 1e-6f, true, false});
    RoPEModule rope({h, GGML_ROPE_TYPE_NEOX, 10000});
    GatedFeedForwardConfig ff{d, 4 * d, false, GatedFeedForwardActivation::Silu};
    ff.fused_swiglu = encoder;
    GatedFeedForwardModule mlp(ff);
    auto value = [=](ggml_tensor * t) { return core::wrap_tensor(t, TensorShape::from_dims({b, t->ne[1], d})); };
    const auto lowering = core::resolve_flash_attention(g.plan.execution().backend(), h, attention)
                              ? ScaledDotProductAttentionLowering::FlashPreserveViews
                              : ScaledDotProductAttentionLowering::Explicit;
    int layer = 0;
    for (const auto & w : weights.layers) {
        auto * packed = g.project(norm.build(c, value(x), w.attention_norm).tensor, w.qkv);
        const auto head = [&](int index) {
            auto * view = ggml_view_4d(ctx, packed, h, 16, n, b, h * packed->nb[0], packed->nb[1], packed->nb[2],
                                       index * d * packed->nb[0]);
            auto v = core::wrap_tensor(view, TensorShape::from_dims({b, n, 16, h}));
            if (index < 2)
                v = rope.build(c, v, positions);
            return TransposeModule({{0, 2, 1, 3}, 4}).build(c, v);
        };
        auto y = ScaledDotProductAttentionModule({h, lowering, GGML_PREC_F32, AttentionCausality::NonCausal})
                     .build(c, head(0), head(1), head(2),
                            layer++ < masked_layers ? std::optional<TensorValue>(mask) : std::nullopt);
        auto * a = ggml_reshape_3d(ctx, ggml_cont(ctx, y.tensor), d, n, b);
        if (encoder && &w == &weights.layers.back()) {
            const auto select = [&](ggml_tensor * t) {
                return ggml_cont(ctx, ggml_view_3d(ctx, t, d, 1, b, t->nb[1], t->nb[2], 0));
            };
            a = select(a);
            x = select(x);
        }
        x = ggml_add(ctx, x, g.project(a, w.out));
        x = ggml_add(ctx, x, mlp.build(c, norm.build(c, value(x), w.mlp_norm), w.mlp).tensor);
    }
    if (!encoder)
        x = ggml_cont(ctx, ggml_view_3d(ctx, x, d, patch, b, x->nb[1], x->nb[2], (n - patch) * x->nb[1]));
    return norm.build(c, value(x), weights.norm).tensor;
}
} // namespace

struct Producer::Impl {
    const Model & model;
    const assets::TensorStorageType llm_storage;
    core::BackendWeightStore store;
    sampling::TorchCudaSamplingPolicy policy;
    std::unique_ptr<CausalDecoderRuntime> base, residual;
    TensorValue embedding;
    LinearWeights fusion;
    const int alignment;
    std::unique_ptr<core::BackendWeightStore> abc_store;
    Graph lookup, prefix, abc, conditioning, encoder, feedback, flow, times;

    Impl(core::ExecutionContext & e, const Model & m, int alignment, core::AttentionPreference attention,
             assets::TensorStorageType llm, assets::TensorStorageType dit_storage)
        : model(m), llm_storage(llm), store(e.backend(), e.backend_type(), "groovamusic", 1 << 20),
          policy(sampling::resolve_torch_cuda_sampling_policy(e.backend_type(), e.config().device, "groovamusic",
                                                              "GroovaMusic")),
          alignment(alignment), lookup(e, "groovamusic.lookup"), prefix(e, "groovamusic.prefix"),
          abc(e, "groovamusic.abc"), conditioning(e, "groovamusic.conditioning"),
          encoder(e, "groovamusic.encoder", 4096), feedback(e, "groovamusic.feedback"),
          flow(e, "groovamusic.flow", 4096), times(e, "groovamusic.times") {
        const Binding bind{store, *m.producer, native};
        const Binding lm_weights{store, *m.producer, llm_storage};
        const Binding estimator{store, *m.producer, dit_storage};
        embedding = store.load_tensor(bind.source, "base_lm._model.embed_tokens.weight", llm_storage,
                                      {m.vocabulary, width});
        if (!core::supports_embedding(e.backend(), embedding.tensor->type, {width, m.vocabulary}))
            throw std::invalid_argument("GroovaMusic llm_weight_type unsupported for embedding lookup on this backend");
        fusion = bind.linear("fusion_concat_proj", 2 * width, width);
        auto base_w = lm_weights.language("base_lm._model", 28);
        auto res_w = lm_weights.language("residual_lm._model", 8);

        auto lm = bind.linear("lm_to_dit_proj", width, width);
        auto res = bind.linear("res_to_dit_proj", width, width);
        auto stop = bind.linear("stop_proj", width, width);
        auto decision = bind.linear("stop_head", width, 2, false);
        auto fsq_in = bind.linear("fsq_layer.in_proj", width, 512);
        auto fsq_out = bind.linear("fsq_layer.out_proj", 512, width);
        auto special = store.load_f32_tensor(bind.source, "feat_encoder.special_token", {1, 1, 1, 1024});
        auto enc_in = bind.linear("feat_encoder.in_proj", channels, 1024);
        auto enc_out = bind.linear("enc_to_lm_proj", 1024, width);
        auto enc = bind.stack("feat_encoder.encoder", 12, 1024, true);
        const std::string p = "feat_decoder.estimator.";
        auto dit = estimator.stack(p + "decoder", 16, width, false);
        auto x_in = estimator.linear(p + "in_proj", channels, width);
        auto cond_in = estimator.linear(p + "cond_proj", channels, width);
        auto out = estimator.linear(p + "out_proj", width, channels);
        auto t1 = estimator.linear(p + "time_mlp.linear_1", width, width);
        auto t2 = estimator.linear(p + "time_mlp.linear_2", width, width);
        auto dt1 = estimator.linear(p + "delta_time_mlp.linear_1", width, width);
        auto dt2 = estimator.linear(p + "delta_time_mlp.linear_2", width, width);
        Vec bias(tokens * tokens, 0);
        // History keys are visible only to history queries until the mask is lifted.
        for (int q = 0; q < tokens; ++q)
            if (q < prefix_tokens || q >= prefix_tokens + history)
                for (int k = prefix_tokens; k < prefix_tokens + history; ++k)
                    bias[q * tokens + k] = -INFINITY;
        const auto mask = store.make_from_f32(TensorShape::from_dims({tokens, tokens}), assets::TensorStorageType::F16,
                                              std::move(bias));
        Vec freq(width / 2);
        for (int i = 0; i < width / 2; ++i)
            freq[i] = 1000.f * std::exp(-std::log(10000.f) * i / (width / 2 - 1));
        auto frequencies = store.make_f32(TensorShape::from_dims({width / 2}), std::move(freq));
        store.upload();
        const bool flash = core::resolve_flash_attention(e.backend(), 128, attention);
        base = std::make_unique<CausalDecoderRuntime>(e, language_config(false, flash), std::move(base_w));
        residual = std::make_unique<CausalDecoderRuntime>(e, language_config(true, flash), std::move(res_w));

        {
            auto * ctx = conditioning.plan.build_context().ggml;
            auto * x = conditioning.begin(width, 2);
            auto * a = ggml_view_2d(ctx, x, width, 1, x->nb[1], 0);
            auto * b = ggml_view_2d(ctx, x, width, 1, x->nb[1], x->nb[1]);
            auto * logits = conditioning.project(ggml_silu(ctx, conditioning.project(a, stop)), decision);
            auto * mu = ggml_concat(ctx, conditioning.project(a, lm), conditioning.project(b, res), 0);
            conditioning.finish(ggml_concat(ctx, mu, logits, 0));
        }
        {
            auto * ctx = feedback.plan.build_context().ggml;
            auto * x = feedback.begin(width, 2);
            auto * a = ggml_view_2d(ctx, x, width, 1, x->nb[1], 0);
            auto * b = ggml_view_2d(ctx, x, width, 1, x->nb[1], x->nb[1]);
            auto * z = ggml_scale(ctx, ggml_round(ctx, ggml_scale(ctx, ggml_tanh(ctx, feedback.project(a, fsq_in)), 9)),
                                  1.f / 9);
            auto * h = feedback.project(z, fsq_out);
            feedback.finish(ggml_concat(ctx, h, feedback.project(ggml_concat(ctx, h, b, 0), fusion), 0));
        }
        {
            auto * ctx = encoder.plan.build_context().ggml;
            auto * x = encoder.project(encoder.begin(channels, patch), enc_in);
            auto * seq = ggml_concat(ctx, ggml_reshape_2d(ctx, special.tensor, 1024, 1), x, 1);
            encoder.finish(encoder.project(transform(encoder, seq, enc, attention), enc_out));
        }
        {
            auto & context = times.plan.build_context();
            auto * x = times.begin(1, 2);
            TimestepEmbeddingModule module(
                {width, width, 1e-6f, TimestepEmbeddingNorm::None, TimestepEmbeddingOrder::SinCos});
            auto embed_time = [&](int row, const LinearWeights & w1, const LinearWeights & w2) {
                auto t = core::wrap_tensor(ggml_view_2d(context.ggml, x, 1, 1, sizeof(float), row * sizeof(float)),
                                           TensorShape::from_dims({1, 1}));
                return module.build(context, t, {frequencies, w1, w2, std::nullopt}).tensor;
            };
            times.finish(ggml_add(context.ggml, embed_time(0, t1, t2), embed_time(1, dt1, dt2)));
        }
        {
            auto * ctx = flow.plan.build_context().ggml;
            auto * input = flow.begin(patch_offset + elements, 1);
            auto * mu = ggml_view_3d(ctx, input, width, 2, 2, width * sizeof(float), 2 * width * sizeof(float), 0);
            auto * time = ggml_view_2d(ctx, input, width, 1, width * sizeof(float), time_offset * sizeof(float));
            auto * cond =
                ggml_view_2d(ctx, input, channels, history, channels * sizeof(float), history_offset * sizeof(float));
            auto * x =
                ggml_view_2d(ctx, input, channels, patch, channels * sizeof(float), patch_offset * sizeof(float));
            auto * shared = ggml_concat(ctx, time, flow.project(cond, cond_in), 1);
            shared = ggml_concat(ctx, shared, flow.project(x, x_in), 1);
            auto * seq = ggml_concat(ctx, mu, ggml_concat(ctx, shared, shared, 2), 1);
            flow.finish(flow.project(transform(flow, seq, dit, attention, m.history_layers, mask), out));
        }
    }

    Vec embed(const std::vector<int32_t> & ids) {
        if (!lookup.output || lookup.input->ne[0] != static_cast<int64_t>(ids.size())) {
            auto * index = lookup.begin(ids.size(), 1, GGML_TYPE_I32);
            auto tokens_in =
                core::wrap_tensor(index, TensorShape::from_dims({static_cast<int64_t>(ids.size())}), GGML_TYPE_I32);
            lookup.finish(EmbeddingModule({model.vocabulary, width})
                              .build(lookup.plan.build_context(), tokens_in, embedding)
                              .tensor);
        }
        return lookup.run(ids);
    }

    int cache_capacity(int required) const {
        return std::min(model.context, (required + alignment - 1) / alignment * alignment);
    }

    void plan_score(std::vector<int32_t> & ids, const Request & r, uint64_t & offset) {
        if (!abc.output) {
            auto & e = abc.plan.execution();
            abc_store = std::make_unique<core::BackendWeightStore>(e.backend(), e.backend_type(),
                                                                   "groovamusic.abc_head", 65536);
            auto head = Binding{*abc_store, *model.producer, llm_storage}.linear("abc_head", width, model.vocabulary, false);
            abc_store->upload();
            abc.finish(abc.project(abc.begin(width, 1), head));
        }
        ids.push_back(model.abc_begin);
        auto h =
            base->prefill_embeddings_into_decode_cache(embed(ids), ids.size(), cache_capacity(ids.size() + r.abc_limit))
                .hidden;
        sampling::HfTorchCpuStream cpu_stream;
        sampling::HfTorchSamplingState state{&policy, r.seed};
        state.cpu_stream = &cpu_stream;
        state.use_offset_blocks = true;
        std::vector<int32_t> ranks;
        Vec ranked, logits;
        sampling::HfSamplerScratch scratch;
        std::mt19937 rng(r.seed);
        h.erase(h.begin(), h.end() - width);
        for (int i = 0; i < r.abc_limit; ++i) {
            abc.run_into(h, logits);
            auto stop = logits[model.abc_end];
            std::fill(logits.begin() + 151643, logits.end(), -INFINITY);
            if (i)
                logits[model.abc_end] = stop;
            int32_t id;
            if (r.temperature == 0) {
                id = sampling::HfLogitsProcessor::argmax(logits.data(), logits.size(), "groovamusic.abc");
            } else {
                // Producer samples descending ranks. Preserve the full population for Torch RNG offsets.
                sampling::HfLogitsProcessor::apply_temperature(logits, r.temperature);
                sampling::HfLogitsProcessor::apply_top_p(logits, r.top_p, 1, scratch);
                ranks.clear();
                for (int j = 0; j < model.vocabulary; ++j)
                    if (std::isfinite(logits[j]))
                        ranks.push_back(j);
                std::sort(ranks.begin(), ranks.end(),
                          [&](int a, int b) { return logits[a] == logits[b] ? a < b : logits[a] > logits[b]; });
                ranked.assign(policy.cuda_fast_path ? ranks.size() : logits.size(), -INFINITY);
                for (size_t j = 0; j < ranks.size(); ++j)
                    ranked[j] = logits[ranks[j]];
                state.population_size = logits.size();
                state.call_index = i;
                state.offset_blocks = offset;
                const auto index = sampling::HfTokenSampler::sample_from_processed_scores(ranked, scratch, rng, &state,
                                                                                          "groovamusic.abc");
                id = ranks.at(index);
                offset += sampling::torch_cuda_tensor_iterator_offset_blocks(logits.size(), policy);
            }
            if (id == model.abc_end)
                break;
            ids.push_back(id);
            if (i + 1 < r.abc_limit)
                h = base->decode_embedding(embed({id})).hidden;
        }
        ids.push_back(model.abc_end);
    }

    void generate(const Request & r, const std::function<void(const Vec &, bool)> & emit) {
        uint64_t offset = 0;
        auto ids = r.prompt;
        if (r.abc_limit)
            plan_score(ids, r, offset);
        ids.push_back(model.audio_begin);
        debug::trace_log_i32("groovamusic.prompt_ids", {static_cast<int64_t>(ids.size())}, ids);
        const int n = ids.size(), capacity = cache_capacity(n + r.max_patches);
        auto h = base->prefill_embeddings_into_decode_cache(embed(ids), n, capacity).hidden;
        if (h.size() != ids.size() * width)
            throw std::runtime_error("GroovaMusic requires all base hidden states");
        if (!prefix.output || prefix.input->ne[1] != n) {
            auto * ctx = prefix.plan.build_context().ggml;
            auto * x = prefix.begin(width, n);
            prefix.finish(prefix.project(ggml_pad(ctx, x, width, 0, 0, 0), fusion));
        }
        auto res = residual->prefill_embeddings_into_decode_cache(prefix.run(h), n, capacity).hidden;
        h.erase(h.begin(), h.end() - width);
        Vec schedule(static_cast<size_t>(r.steps) + 1);
        std::vector<Vec> time_vectors;
        for (int i = 0; i <= r.steps; ++i) {
            float t = 1.f - float(i) / r.steps;
            schedule[i] = 2 * t + std::cos(1.57079632679f * t) - 1;
            if (i == r.steps)
                break;
            time_vectors.push_back(times.run(Vec{schedule[i], 0.f}));
        }
        auto noise = [&](int frames) {
            Vec z(channels * frames);
            sampling::fill_torch_cuda_tensor_iterator_randn(z.data(), z.size(), r.seed, offset, policy);
            offset += sampling::torch_cuda_tensor_iterator_offset_blocks(z.size(), policy);
            Vec y(z.size());
            for (int i = 0; i < frames; ++i)
                for (int j = 0; j < channels; ++j)
                    y[i * channels + j] = z[j * frames + i];
            return y;
        };
        double flow_ms = 0;
        Vec past(history * channels), input(patch_offset + elements), y(2 * elements);
        for (int i = 0; i < r.max_patches; ++i) {
            h.insert(h.end(), res.begin(), res.end());
            const auto mu = conditioning.run(h);
            std::copy_n(mu.begin(), 2 * width, input.begin());
            Vec x = noise(patch), z = noise(history), momentum(elements, 0);
            const int valid = std::min(i * elements, history * channels);
            for (int s = r.zero_star ? std::max(1, int((r.steps + 1) * 0.04)) : 0; s < r.steps; ++s) {
                std::copy_n(time_vectors[s].begin(), width, input.begin() + time_offset);
                const float a = model.history_noise * schedule[s], scale = std::sqrt(1 - a * a) - 1;
                for (int k = history * channels - valid; k < history * channels; ++k) {
                    const float v = past[k];
                    input[history_offset + k] =
                        v + scale * (v - model.mean[k % channels]) + a * model.stddev[k % channels] * z[k];
                }
                std::copy(x.begin(), x.end(), input.end() - elements);
                auto start = std::chrono::steady_clock::now();
                flow.run_into(input, y);
                flow_ms += debug::elapsed_ms(start);
                const float dt = schedule[s] - schedule[s + 1];
                auto pos = y.begin(), neg = pos + elements;
                if (s < int(r.steps * r.switch_ratio)) {
                    float coef = r.zero_star ? std::inner_product(pos, neg, neg, 0.f) /
                                                   (std::inner_product(neg, y.end(), neg, 0.f) + 1e-8f)
                                             : 1;
                    for (int j = 0; j < elements; ++j)
                        x[j] -= dt * (coef * neg[j] + r.guidance * (pos[j] - coef * neg[j]));
                } else {
                    float norm = 0, energy = 0, dot = 0;
                    for (int j = 0; j < elements; ++j) {
                        float m = momentum[j] = pos[j] - neg[j] + r.momentum * momentum[j];
                        norm += m * m;
                        energy += pos[j] * pos[j];
                        dot += m * pos[j];
                    }
                    float factor = r.threshold > 0 ? std::min(1.f, r.threshold / (std::sqrt(norm) + 1e-8f)) : 1;
                    float length = std::sqrt(energy) + 1e-8f;
                    float parallel = (r.eta - 1) * dot / (length * length);
                    for (int j = 0; j < elements; ++j)
                        x[j] -= dt * (pos[j] + (r.guidance - 1) * factor * (momentum[j] + parallel * pos[j]));
                }
            }
            std::move(past.begin() + elements, past.end(), past.begin());
            std::copy(x.begin(), x.end(), past.end() - elements);
            bool final = i + 1 == r.max_patches || (i > r.min_patches && mu.back() > mu[2 * width]);
            emit(x, final);
            if (final) {
                debug::timing_log_scalar("groovamusic.dit_ms", flow_ms);
                break;
            }
            auto curr = encoder.run(x);
            auto state = base->decode_embedding(curr).hidden;
            state.insert(state.end(), curr.begin(), curr.end());
            auto next = feedback.run(state);
            h.assign(next.begin(), next.begin() + width);
            res = residual->decode_embedding(Vec(next.begin() + width, next.end())).hidden;
        }
    }
};

Producer::Producer(core::ExecutionContext & e, const Model & m, int alignment, core::AttentionPreference attention,
             assets::TensorStorageType llm, assets::TensorStorageType dit_storage)
    : impl_(std::make_unique<Impl>(e, m, alignment, attention, llm, dit_storage)) {
}
Producer::~Producer() = default;
void Producer::generate(const Request & request, const std::function<void(const Vec &, bool)> & emit) {
    impl_->generate(request, emit);
}
} // namespace engine::models::groovamusic
