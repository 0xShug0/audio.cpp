#include "engine/community_models/musicgen/pipeline.h"

#include "codec.h"
#include "engine/community_models/musicgen/pattern.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/attention/cross_attention.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/transformers/transformer_blocks.h"
#include "engine/framework/runtime/bounded_static_kv_decode.h"
#include "engine/framework/runtime/graph_optimizer.h"
#include "engine/framework/tokenizers/sentencepiece.h"

#include "ggml-alloc.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace engine::community_models::musicgen {
namespace {

using core::TensorShape;
using core::TensorValue;
constexpr size_t kGraphNodes = 65536;

struct Graph {
    core::ExecutionContext & execution;
    ggml_context * context = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_gallocr_t allocator = nullptr;
    core::HostGraphPlan plan;

    explicit Graph(core::ExecutionContext & source_execution) : execution(source_execution) {
        context = ggml_init({32 * 1024 * 1024, nullptr, true});
        if (!context) throw std::runtime_error("MusicGen graph context allocation failed");
        graph = ggml_new_graph_custom(context, kGraphNodes, false);
        allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(execution.backend()));
    }
    ~Graph() {
        plan.reset();
        core::release_backend_graph_resources(execution.backend(), graph, true);
        ggml_gallocr_free(allocator);
        ggml_free(context);
    }
    void allocate() {
        if (execution.backend_type() == core::BackendType::Cpu) {
            auto options = runtime::graph_optimization_options_for_backend(runtime::GraphOptimizationBackend::Other);
            options.backend = runtime::GraphOptimizationBackend::Cpu;
            options.fold_broadcast_repeats = true;
            runtime::optimize_graph(*graph, options);
        }
        core::validate_backend_graph_supported(execution.backend(), graph, "MusicGen");
        if (!ggml_gallocr_alloc_graph(allocator, graph))
            throw std::runtime_error("MusicGen graph allocation failed");
        core::prepare_host_graph_plan(execution, graph, plan);
    }
    void compute() {
        if (core::compute_graph(execution, graph, plan, "MusicGen") != GGML_STATUS_SUCCESS)
            throw std::runtime_error("MusicGen graph execution failed");
    }
};

} // namespace

struct MusicGenPipeline::Impl {
    std::shared_ptr<const MusicGenAssets> assets;
    core::ExecutionContext & execution;
    std::shared_ptr<tokenizers::SentencePieceTokenizer> tokenizer;
    modules::T5EncoderRuntime text;
    MusicGenLmWeights lm;
    EncodecDecoderRuntime codec;

    struct Graphs {
        core::ExecutionContext & execution;
        const MusicGenAssets & assets;
        int64_t capacity = 0;
        int64_t n_ctx = 0;
        std::unique_ptr<ggml_context, decltype(&ggml_free)> state_context{nullptr, ggml_free};
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> state_buffer{nullptr, ggml_backend_buffer_free};
        std::array<TensorValue, 4> tokens;
        TensorValue position, slot, causal_mask, memory_mask, text_hidden;
        // Stream 0 is the conditional branch, stream 1 the null (unconditional) branch.
        std::array<std::vector<TensorValue>, 2> keys, values, cross_key, cross_value;
        std::array<runtime::TransformerKVCache, 2> caches;
        std::array<std::unique_ptr<Graph>, 2> decoders;
        std::array<std::array<TensorValue, 4>, 2> logits;
        Graph encoder;
        runtime::BoundedStaticKVDecodeCursor cursor;

        Graphs(core::ExecutionContext & source_execution, const MusicGenAssets & source_assets,
               const MusicGenLmWeights & weights, int64_t required_steps, int64_t required_ctx)
            : execution(source_execution), assets(source_assets),
              capacity(((required_steps + 255) / 256) * 256), n_ctx(required_ctx),
              encoder(execution) {
            decoders[0] = std::make_unique<Graph>(execution);
            decoders[1] = std::make_unique<Graph>(execution);
            state_context.reset(ggml_init({1024 * 1024, nullptr, true}));
            if (!state_context) throw std::runtime_error("MusicGen cache context allocation failed");
            core::ModuleBuildContext state_ctx{};
            state_ctx.ggml = state_context.get();
            state_ctx.backend_type = execution.backend_type();
            for (auto & token : tokens)
                token = core::make_tensor(state_ctx, GGML_TYPE_I32, TensorShape::from_dims({1, 1}));
            position = core::make_tensor(state_ctx, GGML_TYPE_F32, TensorShape::from_dims({1, 1, assets.dim}));
            slot = core::make_tensor(state_ctx, GGML_TYPE_I32, TensorShape::from_dims({1}));
            causal_mask = core::make_tensor(state_ctx, GGML_TYPE_F16, TensorShape::from_dims({1, capacity}));
            memory_mask = core::make_tensor(state_ctx, GGML_TYPE_I32, TensorShape::from_dims({1, n_ctx}));
            text_hidden = core::make_tensor(state_ctx, GGML_TYPE_F32, TensorShape::from_dims({1, n_ctx, assets.cond_dim}));
            for (int stream = 0; stream < 2; ++stream) {
                for (int64_t layer = 0; layer < assets.layers; ++layer) {
                    keys[stream].push_back(core::make_tensor(state_ctx, GGML_TYPE_F16,
                        TensorShape::from_dims({1, capacity, assets.heads, assets.head_dim})));
                    values[stream].push_back(core::make_tensor(state_ctx, GGML_TYPE_F16,
                        TensorShape::from_dims({1, capacity, assets.heads, assets.head_dim})));
                    cross_key[stream].push_back(core::make_tensor(state_ctx, GGML_TYPE_F32,
                        TensorShape::from_dims({1, assets.heads, n_ctx, assets.head_dim})));
                    cross_value[stream].push_back(core::make_tensor(state_ctx, GGML_TYPE_F32,
                        TensorShape::from_dims({1, assets.heads, n_ctx, assets.head_dim})));
                }
            }
            state_buffer.reset(ggml_backend_alloc_ctx_tensors(state_context.get(), execution.backend()));
            if (!state_buffer) throw std::runtime_error("MusicGen KV allocation failed");
            for (int stream = 0; stream < 2; ++stream)
                caches[stream] = runtime::TransformerKVCache(capacity, assets.dim,
                    keys[stream], values[stream], {true, false});
            build_encoder(weights);
            build_decoders(weights);
            // Null-branch cross-attention context is exactly zero (zeroed after cond_proj
            // by construction here: the tensors were never written by the encoder graph).
            const std::vector<float> zeros(static_cast<size_t>(assets.heads * n_ctx * assets.head_dim), 0.0f);
            for (int64_t layer = 0; layer < assets.layers; ++layer) {
                core::write_tensor_f32(cross_key[1][layer], zeros);
                core::write_tensor_f32(cross_value[1][layer], zeros);
            }
            core::write_tensor_i32(memory_mask, std::vector<int32_t>(static_cast<size_t>(n_ctx), 1));
        }

        ~Graphs() { ggml_backend_synchronize(execution.backend()); }

        void build_encoder(const MusicGenLmWeights & weights) {
            core::ModuleBuildContext ctx{};
            ctx.ggml = encoder.context;
            ctx.backend_type = execution.backend_type();
            ctx.module_instance_name = "musicgen.encoder";
            ggml_set_input(text_hidden.tensor);
            auto projected = modules::LinearModule({assets.cond_dim, assets.dim, true})
                .build(ctx, text_hidden, weights.cond_proj);
            modules::AttentionConfig cross_config{assets.dim, assets.heads, false};
            cross_config.use_packed_kv = true;
            for (int64_t layer = 0; layer < assets.layers; ++layer) {
                const auto projected_kv = modules::CrossAttentionModule(cross_config)
                    .build_key_value(ctx, projected, weights.layers[static_cast<size_t>(layer)].cross_attention);
                ggml_build_forward_expand(encoder.graph,
                    ggml_cpy(ctx.ggml, projected_kv.key.tensor, cross_key[0][layer].tensor));
                ggml_build_forward_expand(encoder.graph,
                    ggml_cpy(ctx.ggml, projected_kv.value.tensor, cross_value[0][layer].tensor));
            }
            encoder.allocate();
        }

        void build_decoders(const MusicGenLmWeights & weights) {
            modules::TransformerDecoderBlockConfig block_config{assets.dim, assets.heads, assets.ff_dim};
            block_config.eps = 1e-5f;
            block_config.use_bias = false;
            block_config.activation = modules::FeedForwardActivation::Gelu;
            block_config.use_packed_qkv = true;
            block_config.use_packed_kv = true;
            for (int stream = 0; stream < 2; ++stream) {
                Graph & decoder = *decoders[stream];
                core::ModuleBuildContext ctx{};
                ctx.ggml = decoder.context;
                ctx.backend_type = execution.backend_type();
                ctx.module_instance_name = stream == 0 ? "musicgen.decoder.cond" : "musicgen.decoder.null";
                for (auto & token : tokens) ggml_set_input(token.tensor);
                for (auto input : {position, slot, causal_mask, memory_mask}) ggml_set_input(input.tensor);
                auto x = modules::EmbeddingModule({assets.card + 1, assets.dim})
                    .build(ctx, tokens[0], weights.embeddings[0]);
                for (int64_t q = 1; q < assets.n_q; ++q) {
                    auto next = modules::EmbeddingModule({assets.card + 1, assets.dim})
                        .build(ctx, tokens[static_cast<size_t>(q)], weights.embeddings[static_cast<size_t>(q)]);
                    x = modules::AddModule{}.build(ctx, x, next);
                }
                x = modules::AddModule{}.build(ctx, x, position);
                for (int64_t layer = 0; layer < assets.layers; ++layer) {
                    const size_t index = static_cast<size_t>(layer);
                    x = modules::TransformerDecoderBlockModule(block_config).build_cached_tail(ctx, x,
                        weights.layers[index], keys[stream][index], values[stream][index], slot, causal_mask,
                        modules::CrossAttentionKeyValue{cross_key[stream][index], cross_value[stream][index]},
                        memory_mask);
                }
                x = modules::LayerNormModule({assets.dim}).build(ctx, x, weights.out_norm);
                for (int64_t q = 0; q < assets.n_q; ++q) {
                    const size_t index = static_cast<size_t>(q);
                    logits[stream][index] = modules::LinearModule({assets.dim, assets.card, false})
                        .build(ctx, x, weights.heads[index]);
                    ggml_set_output(logits[stream][index].tensor);
                    ggml_build_forward_expand(decoder.graph, logits[stream][index].tensor);
                }
                decoder.allocate();
            }
        }
    };

    std::unique_ptr<Graphs> graphs;

    Impl(std::shared_ptr<const MusicGenAssets> source_assets, core::ExecutionContext & context,
         assets::TensorStorageType storage_type)
        : assets(std::move(source_assets)), execution(context),
          tokenizer(tokenizers::load_sentencepiece_tokenizer(assets->resources.require_file("tokenizer"))),
          text(context, assets->text_config,
              [a = assets, &context, storage_type] { return load_musicgen_text_weights(*a, context, storage_type); },
              [] { modules::T5EncoderRuntimeConfig c; c.label = "musicgen.text"; c.sequence_padding_multiple = 16; return c; }()),
          lm(load_musicgen_lm_weights(*assets, context, storage_type)),
          codec(*assets, context) {}

    runtime::AudioBuffer generate(const std::string & prompt, const GenerationOptions & options,
                                  GenerationInfo * info) {
        const auto started = std::chrono::steady_clock::now();
        if (info) info->first_logits.clear();
        const bool empty = prompt.empty();
        enum class Mode { Guided, CondOnly, UncondOnly };
        const Mode mode = use_guidance(options.guidance_scale, empty) ? Mode::Guided
            : empty || options.guidance_scale == 0.0f ? Mode::UncondOnly
            : Mode::CondOnly;

        std::vector<int32_t> token_ids;
        std::vector<float> text_rows;
        if (mode != Mode::UncondOnly) {
            token_ids = tokenizer->tokenize(prompt).token_ids;
            if (static_cast<int64_t>(token_ids.size()) >= assets->max_text_tokens)
                token_ids.resize(static_cast<size_t>(assets->max_text_tokens - 1));
            token_ids.push_back(1); // T5 EOS, retained after truncation.
            text_rows = text.encode_batch({token_ids}).front();
        }
        const int64_t n_ctx = mode == Mode::UncondOnly ? 1 : static_cast<int64_t>(token_ids.size());
        const int64_t timesteps = std::max<int64_t>(1,
            static_cast<int64_t>(std::llround(options.duration_sec * assets->frame_rate)));
        std::vector<int32_t> delays;
        for (int64_t q = 0; q < assets->n_q; ++q) delays.push_back(static_cast<int32_t>(q));
        const DelayPattern pattern(delays, static_cast<int32_t>(timesteps));
        const int32_t steps = pattern.steps();

        if (!graphs || graphs->capacity < steps || graphs->n_ctx != n_ctx)
            graphs = std::make_unique<Graphs>(execution, *assets, lm, steps, n_ctx);
        auto & g = *graphs;
        if (mode != Mode::UncondOnly) {
            core::write_tensor_f32(g.text_hidden, text_rows);
            g.encoder.compute();
        }
        for (int stream = 0; stream < 2; ++stream) g.caches[stream].clear_on_backend();
        g.cursor.reset_to_empty(g.capacity);

        std::vector<int32_t> sequence(static_cast<size_t>(assets->n_q) * steps,
                                      static_cast<int32_t>(assets->special_token_id));
        const auto mask = pattern_mask(pattern);
        SamplingRng rng(options.seed);
        std::vector<float> scratch;
        std::array<std::vector<float>, 4> cond_logits, uncond_logits, combined;
        for (auto & row : cond_logits) row.resize(static_cast<size_t>(assets->card));
        for (auto & row : uncond_logits) row.resize(static_cast<size_t>(assets->card));
        for (auto & row : combined) row.resize(static_cast<size_t>(assets->card));
        std::vector<float> causal(static_cast<size_t>(g.capacity),
                                  -std::numeric_limits<float>::infinity());

        const auto lm_started = std::chrono::steady_clock::now();
        for (int32_t step = 0; step + 1 < steps; ++step) {
            for (int64_t q = 0; q < assets->n_q; ++q) {
                const int32_t token = sequence[static_cast<size_t>(q * steps + step)];
                core::write_tensor_i32(g.tokens[static_cast<size_t>(q)], &token, 1);
            }
            core::write_tensor_f32(g.position, sinusoidal_position(step, assets->dim));
            const auto cursor = g.cursor.next_step();
            const int32_t slot = static_cast<int32_t>(cursor.cache_slot);
            core::write_tensor_i32(g.slot, &slot, 1);
            causal[static_cast<size_t>(cursor.position)] = 0.0f;
            core::write_tensor_f16(g.causal_mask, causal);

            if (mode != Mode::UncondOnly) {
                g.decoders[0]->compute();
                g.caches[0].advance_after_direct_append(1);
                for (int64_t q = 0; q < assets->n_q; ++q)
                    core::read_tensor_f32_into(g.logits[0][q].tensor, cond_logits[static_cast<size_t>(q)]);
            }
            if (mode != Mode::CondOnly) {
                g.decoders[1]->compute();
                g.caches[1].advance_after_direct_append(1);
                for (int64_t q = 0; q < assets->n_q; ++q)
                    core::read_tensor_f32_into(g.logits[1][q].tensor, uncond_logits[static_cast<size_t>(q)]);
            }
            g.cursor.advance_after_direct_append(1);

            for (int64_t q = 0; q < assets->n_q; ++q) {
                const size_t index = static_cast<size_t>(q);
                const float * row = nullptr;
                if (mode == Mode::Guided) {
                    for (int64_t v = 0; v < assets->card; ++v)
                        combined[index][static_cast<size_t>(v)] =
                            uncond_logits[index][static_cast<size_t>(v)] +
                            (cond_logits[index][static_cast<size_t>(v)] - uncond_logits[index][static_cast<size_t>(v)]) *
                                options.guidance_scale;
                    row = combined[index].data();
                } else if (mode == Mode::CondOnly) {
                    row = cond_logits[index].data();
                } else {
                    row = uncond_logits[index].data();
                }
                for (int64_t v = 0; v < assets->card; ++v) {
                    if (!std::isfinite(row[v]))
                        throw std::runtime_error("MusicGen decoder produced non-finite logits");
                }
                if (info && step == 0) {
                    if (info->first_logits.empty())
                        info->first_logits.resize(static_cast<size_t>(assets->n_q * assets->card));
                    std::copy(row, row + assets->card,
                              info->first_logits.begin() + static_cast<size_t>(q * assets->card));
                }
                int32_t & slot_token = sequence[static_cast<size_t>(q * steps + step + 1)];
                if (!mask[static_cast<size_t>(q * steps + step + 1)]) {
                    slot_token = static_cast<int32_t>(assets->special_token_id);
                } else {
                    // Clamp before narrowing: an out-of-range top_k behaves as
                    // "no cutoff" (full distribution) instead of wrapping negative.
                    const int32_t top_k = static_cast<int32_t>(
                        std::min<int64_t>(options.top_k, assets->card));
                    slot_token = sample_top_k(row, static_cast<int32_t>(assets->card),
                        top_k, options.temperature, rng, scratch);
                }
            }
        }
        debug::timing_log_scalar("musicgen.lm_ms", debug::elapsed_ms(lm_started));

        const auto codes = revert_pattern_sequence(pattern, sequence,
                                                   static_cast<int32_t>(assets->special_token_id));
        for (const int32_t code : codes) {
            if (code < 0 || code >= assets->card)
                throw std::runtime_error("MusicGen generation left an unfilled code position");
        }
        auto audio = codec.decode(codes, timesteps);
        // EnCodec output is not bounded to [-1, 1]; dividing by the peak only when it
        // clips avoids turning transients into a brick-wall limiter at 16-bit write.
        const float peak = *std::max_element(audio.samples.begin(), audio.samples.end(),
            [](float a, float b) { return std::abs(a) < std::abs(b); });
        if (std::abs(peak) > 1.0f) {
            const float scale = 1.0f / std::abs(peak);
            for (float & sample : audio.samples) sample *= scale;
        }
        debug::timing_log_scalar("musicgen.wall_ms", debug::elapsed_ms(started));
        return audio;
    }
};

MusicGenPipeline::MusicGenPipeline(std::shared_ptr<const MusicGenAssets> assets,
                                   core::ExecutionContext & execution,
                                   assets::TensorStorageType storage)
    : impl_(std::make_unique<Impl>(std::move(assets), execution, storage)) {}
MusicGenPipeline::~MusicGenPipeline() = default;

runtime::AudioBuffer MusicGenPipeline::generate(const std::string & prompt, const GenerationOptions & options) {
    return impl_->generate(prompt, options, nullptr);
}

runtime::AudioBuffer MusicGenPipeline::generate(const std::string & prompt, const GenerationOptions & options,
                                                GenerationInfo & info) {
    return impl_->generate(prompt, options, &info);
}

} // namespace engine::community_models::musicgen
