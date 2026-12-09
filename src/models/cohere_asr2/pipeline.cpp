#include "engine/models/cohere_asr2/model.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/attention/grouped_query_attention.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/optimizations/fast_kv_modules.h"
#include "engine/framework/modules/positional_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/sampling/hf_sampler.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <iterator>
#include <numeric>
#include <stdexcept>

namespace engine::models::cohere_asr2 {
namespace {
using core::TensorValue;
using core::TensorShape;
using core::ModuleBuildContext;

// Cohere's attention shares projection, per-head normalization and RoPE across
// the encoder and decoder. Only the decoder self-attention uses grouped KV.
TensorValue project_heads(ModuleBuildContext & ctx, const TensorValue & input,
    const modules::LinearWeights & weights, int64_t heads, int64_t dim,
    const modules::NormWeights * norm, float eps, const TensorValue * positions, float theta) {
    auto x = modules::LinearModule({input.shape.dims[2], heads * dim, weights.bias.has_value()}).build(ctx, input, weights);
    x = core::reshape_tensor(ctx, x, TensorShape::from_dims({input.shape.dims[0], input.shape.dims[1], heads, dim}));
    if (norm) x = modules::RMSNormModule({dim, eps, true, false}).build(ctx, x, *norm);
    if (positions) x = modules::RoPEModule({dim, GGML_ROPE_TYPE_NEOX, theta}).build(ctx, x, *positions);
    return x;
}

TensorValue attend(ModuleBuildContext & ctx, ggml_backend_t backend, TensorValue q, TensorValue k, TensorValue v,
    const TensorValue & mask, const modules::LinearWeights & out, int64_t width) {
    q = modules::TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, q);
    k = modules::TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, k);
    v = modules::TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, v);
    TensorValue x;
    if (q.shape.dims[1] != k.shape.dims[1]) {
        modules::GroupedQueryAttentionConfig config;
        config.head_dim = q.shape.dims[3];
        config.lowering = modules::GroupedQueryAttentionLowering::FlashGrouped;
        x = modules::GroupedQueryAttentionModule(config).build(ctx, q, k, v, mask);
        if (!ggml_backend_supports_op(backend, x.tensor)) {
            config.lowering = modules::GroupedQueryAttentionLowering::ManualRepeat;
            x = modules::GroupedQueryAttentionModule(config).build(ctx, q, k, v, mask);
        }
    } else {
        modules::ScaledDotProductAttentionConfig config;
        config.head_dim = q.shape.dims[3];
        config.lowering = modules::ScaledDotProductAttentionLowering::Flash;
        config.pad_head_dim = ctx.backend_type != core::BackendType::Cpu;
        x = modules::ScaledDotProductAttentionModule(config).build(ctx, q, k, v, mask);
        // Padding adds an output slice; check its underlying flash operation.
        auto * attention = x.tensor->view_src ? x.tensor->view_src : x.tensor;
        if (!ggml_backend_supports_op(backend, attention)) {
            config.lowering = modules::ScaledDotProductAttentionLowering::Explicit;
            x = modules::ScaledDotProductAttentionModule(config).build(ctx, q, k, v, mask);
        }
    }
    x = core::ensure_backend_addressable_layout(ctx, x);
    x = core::reshape_tensor(ctx, x, TensorShape::from_dims({q.shape.dims[0], q.shape.dims[2], width}));
    return modules::LinearModule({width, width, out.bias.has_value()}).build(ctx, x, out);
}
}  // namespace

struct Pipeline::Graphs {
    core::PreparedGraph owner;
    core::PreparedGraph::GraphId decode;
    TensorValue features, encoder_positions, encoder_mask, encoded, token, position, slot, causal_mask, cross_mask, logits;
    std::vector<TensorValue> keep, keys, values, cross_keys, cross_values;
    TensorValue alignment_mask, inverse_count, ctc_logits, boundary_logits, parents;
    int64_t frames, cache_steps;

    Graphs(const Assets & a, const Weights & w, core::ExecutionContext & execution, int64_t frames, int64_t decoder_steps, const AlignmentWeights * alignment, int64_t beams, int64_t capacity)
        : owner(execution, {"cohere_asr2", 32 * 1024 * 1024, 65536, 1024 * 1024}), frames(frames), cache_steps(capacity ? capacity : a.config.context_length) {
        const auto & c = a.config;
        auto & state = owner.persistent_build_context();
        features = core::make_tensor(state, GGML_TYPE_F32, TensorShape::from_dims({1, frames * 8, 128}));
        encoder_positions = core::make_tensor(state, GGML_TYPE_I32, TensorShape::from_dims({frames}));
        encoder_mask = core::make_tensor(state, GGML_TYPE_F16, TensorShape::from_dims({1, 1, frames, frames}));
        for (const auto size : {frames * 4, frames * 2, frames})
            keep.push_back(core::make_tensor(state, GGML_TYPE_I32, TensorShape::from_dims({1, size})));
        if (decoder_steps > 0) {
            token = core::make_tensor(state, GGML_TYPE_I32, TensorShape::from_dims({beams, decoder_steps}));
            position = core::make_tensor(state, GGML_TYPE_I32, TensorShape::from_dims({decoder_steps}));
            slot = core::make_tensor(state, GGML_TYPE_I32, TensorShape::from_dims({beams > 1 ? beams : decoder_steps}));
            if (beams > 1) parents = core::make_tensor(state, GGML_TYPE_I32, TensorShape::from_dims({beams}));
            causal_mask = core::make_tensor(state, GGML_TYPE_F16, TensorShape::from_dims({beams, 1, decoder_steps, cache_steps}));
            cross_mask = core::make_tensor(state, GGML_TYPE_F16, TensorShape::from_dims({beams, 1, decoder_steps, frames}));
            for (int64_t i = 0; i < c.decoder_layers; ++i) {
                keys.push_back(core::make_tensor(state, GGML_TYPE_F32, TensorShape::from_dims({beams, cache_steps, c.decoder_kv_heads, c.head_dim})));
                values.push_back(core::make_tensor(state, GGML_TYPE_F32, keys.back().shape));
                cross_keys.push_back(core::make_tensor(state, GGML_TYPE_F32, TensorShape::from_dims({beams, frames, c.decoder_heads, c.head_dim})));
                cross_values.push_back(core::make_tensor(state, GGML_TYPE_F32, cross_keys.back().shape));
            }
        }
        if (alignment) {
            alignment_mask = core::make_tensor(state, GGML_TYPE_F32, TensorShape::from_dims({1, 1, frames * 8}));
            inverse_count = core::make_tensor(state, GGML_TYPE_F32, TensorShape::from_dims({1, 1, 1}));
        }
        owner.allocate_persistent();
        auto & ctx = owner.build_context();
        auto x = core::reshape_tensor(ctx, features, TensorShape::from_dims({1, 1, frames * 8, 128}));
        x = modules::Conv2dModule({1, 256, 3, 3, 2, 2, 1, 1}).build(ctx, x, w.subsampling.input_conv);
        x = modules::SiluModule().build(ctx, x);
        x = modules::TimeMask4dModule().build(ctx, x, keep[0]);
        for (size_t i = 0; i < 2; ++i) {
            x = modules::DepthwiseConv2dModule({256, 3, 3, 2, 2, 1, 1}).build(ctx, x, w.subsampling.stages[i].depthwise);
            x = modules::TimeMask4dModule().build(ctx, x, keep[i + 1]);
            x = modules::Conv2dModule({256, 256, 1, 1}).build(ctx, x, w.subsampling.stages[i].pointwise);
            x = modules::SiluModule().build(ctx, x);
            x = modules::TimeMask4dModule().build(ctx, x, keep[i + 1]);
        }
        x = modules::TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, x);
        x = core::ensure_backend_addressable_layout(ctx, x);
        x = core::reshape_tensor(ctx, x, TensorShape::from_dims({1, frames, 4096}));
        x = modules::LinearModule({4096, c.encoder_width}).build(ctx, x, w.subsampling.projection);
        modules::GatedFeedForwardConfig ffn{c.encoder_width, c.encoder_ffn, true, modules::GatedFeedForwardActivation::Silu};
        const int64_t dim = c.encoder_width / c.encoder_heads;
        TensorValue timestamp_states, boundary_states;
        for (size_t index = 0; index < w.encoder.size(); ++index) {
            const auto & layer = w.encoder[index];
            auto residual = x;
            x = modules::RMSNormModule({c.encoder_width, c.eps, true, false}).build(ctx, x, layer.ffn1_norm);
            x = modules::GatedFeedForwardModule(ffn).build(ctx, x, layer.ffn1);
            x = modules::AddModule().build(ctx, residual, modules::ScaleBiasModule({0.5f}).build(ctx, x));
            residual = x;
            x = modules::RMSNormModule({c.encoder_width, c.eps, true, false}).build(ctx, x, layer.attention_norm);
            const auto & aw = layer.attention;
            auto q = project_heads(ctx, x, aw.q, c.encoder_heads, dim, &aw.q_norm, c.eps, &encoder_positions, c.encoder_theta);
            auto k = project_heads(ctx, x, aw.k, c.encoder_heads, dim, &aw.k_norm, c.eps, &encoder_positions, c.encoder_theta);
            auto v = project_heads(ctx, x, aw.v, c.encoder_heads, dim, nullptr, c.eps, nullptr, 0);
            x = modules::AddModule().build(ctx, residual, attend(ctx, execution.backend(), q, k, v, encoder_mask, aw.out, c.encoder_width));
            residual = x;
            x = modules::RMSNormModule({c.encoder_width, c.eps, true, false}).build(ctx, x, layer.conv_norm);
            x = modules::LinearModule({c.encoder_width, 2 * c.encoder_width}).build(ctx, x, layer.conv.pointwise_in);
            x = modules::GLUModule({true}).build(ctx, x);
            x = modules::MaskingModule().build(ctx, x, keep.back());
            x = modules::TransposeModule({{0, 2, 1}, 3}).build(ctx, x);
            x = modules::DepthwiseConv1dModule({c.encoder_width, c.conv_kernel, 1, static_cast<int>(c.conv_kernel / 2)}).build(ctx, x, layer.conv.depthwise);
            x = modules::TransposeModule({{0, 2, 1}, 3}).build(ctx, x);
            x = core::ensure_backend_addressable_layout(ctx, x);
            auto scale = core::reshape_tensor(ctx, layer.conv.depthwise_norm.scale, TensorShape::from_dims({1, 1, c.encoder_width}));
            auto bias = core::reshape_tensor(ctx, layer.conv.depthwise_norm.bias, TensorShape::from_dims({1, 1, c.encoder_width}));
            x = modules::AddModule().build(ctx, modules::MulModule().build(ctx, x, modules::RepeatModule({x.shape}).build(ctx, scale)), modules::RepeatModule({x.shape}).build(ctx, bias));
            x = modules::SiluModule().build(ctx, x);
            x = modules::LinearModule({c.encoder_width, c.encoder_width}).build(ctx, x, layer.conv.pointwise_out);
            x = modules::AddModule().build(ctx, residual, x);
            residual = x;
            x = modules::RMSNormModule({c.encoder_width, c.eps, true, false}).build(ctx, x, layer.ffn2_norm);
            x = modules::GatedFeedForwardModule(ffn).build(ctx, x, layer.ffn2);
            x = modules::AddModule().build(ctx, residual, modules::ScaleBiasModule({0.5f}).build(ctx, x));
            if (alignment && static_cast<int64_t>(index) == c.timestamp_layer) timestamp_states = x;
            if (alignment && static_cast<int64_t>(index) == c.boundary_layer) boundary_states = x;
        }
        encoded = modules::RMSNormModule({c.encoder_width, c.eps, true, false}).build(ctx, x, w.encoder_norm);
        if (decoder_steps > 0) {
            x = modules::LinearModule({c.encoder_width, c.decoder_width, false}).build(ctx, encoded, w.bridge);
            for (size_t i = 0; i < w.decoder.size(); ++i) {
                const auto & aw = w.decoder[i].cross;
                auto k = project_heads(ctx, x, aw.k, c.decoder_heads, c.head_dim, &aw.k_norm, c.eps, nullptr, 0);
                auto v = project_heads(ctx, x, aw.v, c.decoder_heads, c.head_dim, nullptr, c.eps, nullptr, 0);
                if (beams > 1) {
                    k = modules::RepeatModule({cross_keys[i].shape}).build(ctx, k);
                    v = modules::RepeatModule({cross_values[i].shape}).build(ctx, v);
                }
                ggml_build_forward_expand(owner.graph(), ggml_cpy(ctx.ggml, k.tensor, cross_keys[i].tensor));
                ggml_build_forward_expand(owner.graph(), ggml_cpy(ctx.ggml, v.tensor, cross_values[i].tensor));
            }
        }
        if (alignment) {
            const auto outputs = build_alignment_head(ctx, c, *alignment, timestamp_states, boundary_states, features, alignment_mask, inverse_count);
            ctc_logits = outputs.first;
            boundary_logits = outputs.second;
            ggml_build_forward_expand(owner.graph(), ctc_logits.tensor);
            ggml_build_forward_expand(owner.graph(), boundary_logits.tensor);
            ggml_set_input(alignment_mask.tensor);
            ggml_set_input(inverse_count.tensor);
        }
        if (decoder_steps > 0) {
            decode = owner.add_graph("decode");
            x = modules::EmbeddingModule({c.vocab_size, c.decoder_width}).build(ctx, token, w.embedding);
            ffn = {c.decoder_width, c.decoder_ffn, false, modules::GatedFeedForwardActivation::Silu};
            for (size_t i = 0; i < w.decoder.size(); ++i) {
                const auto & layer = w.decoder[i];
                auto residual = x;
                x = modules::RMSNormModule({c.decoder_width, c.eps, true, false}).build(ctx, x, layer.self_norm);
                const auto & aw = layer.self;
                auto q = project_heads(ctx, x, aw.q, c.decoder_heads, c.head_dim, &aw.q_norm, c.eps, &position, c.decoder_theta);
                auto k = project_heads(ctx, x, aw.k, c.decoder_kv_heads, c.head_dim, &aw.k_norm, c.eps, &position, c.decoder_theta);
                auto v = project_heads(ctx, x, aw.v, c.decoder_kv_heads, c.head_dim, nullptr, c.eps, nullptr, 0);
                const modules::FastKVSetRowsModule update({modules::FastKVSetRowsMode::BackendViewOptimized});
                if (beams > 1) {
                    // Materialize the selected parents before updating any row.
                    // Duplicate parents and cyclic row permutations are safe;
                    // the cache snapshot and writeback remain on the backend.
                    const int64_t elements = cache_steps * c.decoder_kv_heads * c.head_dim;
                    const auto flat_keys = core::reshape_tensor(ctx, keys[i], TensorShape::from_dims({beams, elements}));
                    const auto flat_values = core::reshape_tensor(ctx, values[i], TensorShape::from_dims({beams, elements}));
                    auto selected_keys = modules::EmbeddingModule({beams, elements}).build(ctx, parents, flat_keys);
                    auto selected_values = modules::EmbeddingModule({beams, elements}).build(ctx, parents, flat_values);
                    selected_keys = core::reshape_tensor(ctx, selected_keys, keys[i].shape);
                    selected_values = core::reshape_tensor(ctx, selected_values, values[i].shape);
                    k = update.build(ctx, selected_keys, k, slot);
                    v = update.build(ctx, selected_values, v, slot);
                    ggml_build_forward_expand(owner.graph(decode), ggml_cpy(ctx.ggml, k.tensor, keys[i].tensor));
                    ggml_build_forward_expand(owner.graph(decode), ggml_cpy(ctx.ggml, v.tensor, values[i].tensor));
                } else if (decoder_steps == 1) {
                    k = update.build(ctx, keys[i], k, slot);
                    v = update.build(ctx, values[i], v, slot);
                } else {
                    k = update.build_block(ctx, keys[i], k, slot);
                    v = update.build_block(ctx, values[i], v, slot);
                }
                x = modules::AddModule().build(ctx, residual, attend(ctx, execution.backend(), q, k, v, causal_mask, aw.out, c.decoder_width));
                residual = x;
                x = modules::RMSNormModule({c.decoder_width, c.eps, true, false}).build(ctx, x, layer.cross_norm);
                q = project_heads(ctx, x, layer.cross.q, c.decoder_heads, c.head_dim, &layer.cross.q_norm, c.eps, nullptr, 0);
                x = modules::AddModule().build(ctx, residual, attend(ctx, execution.backend(), q, cross_keys[i], cross_values[i], cross_mask, layer.cross.out, c.decoder_width));
                residual = x;
                x = modules::RMSNormModule({c.decoder_width, c.eps, true, false}).build(ctx, x, layer.ffn_norm);
                x = modules::AddModule().build(ctx, residual, modules::GatedFeedForwardModule(ffn).build(ctx, x, layer.ffn));
            }
            x = modules::RMSNormModule({c.decoder_width, c.eps, true, false}).build(ctx, x, w.decoder_norm);
            logits = modules::LinearModule({c.decoder_width, c.vocab_size, false}).build(ctx, x, {w.embedding, std::nullopt});
            ggml_build_forward_expand(owner.graph(decode), logits.tensor);
            if (beams > 1) ggml_set_input(parents.tensor);
            for (auto input : {token, position, slot, causal_mask, cross_mask}) ggml_set_input(input.tensor);
        }
        for (auto input : {features, encoder_positions, encoder_mask}) ggml_set_input(input.tensor);
        for (auto input : keep) ggml_set_input(input.tensor);
        owner.allocate();
        debug::timing_log_scalar("cohere_asr2.graph.workspace_mb", owner.workspace_bytes() / 1048576.0);
        debug::timing_log_scalar("cohere_asr2.graph.persistent_mb", owner.persistent_bytes() / 1048576.0);
    }
};

Pipeline::Pipeline(const Assets & a, const Weights & w, core::ExecutionContext & execution)
    : assets_(a), weights_(w), execution_(execution), graphs_(2) {}
Pipeline::~Pipeline() = default;

Pipeline::Graphs & Pipeline::encode(const std::vector<float> & samples, int64_t decoder_steps, bool alignment, int64_t num_beams, int64_t cache_steps) {
    if (samples.size() < 320 || samples.size() > 35 * 16000)
        throw std::runtime_error("Cohere Transcribe 2.0 requires 20 ms to 35 s chunks");
    const auto mel = assets_.frontend->extract_mono(samples, {true, audio::ValidFrameRule::FloorHops}, execution_.config().threads);
    const int64_t valid = static_cast<int64_t>(samples.size()) / 160;
    const int64_t frames = ((valid + 7) / 8 + 31) / 32 * 32;
    if (alignment && !alignment_weights_) alignment_weights_ = load_alignment_weights(assets_, execution_);
    const auto key = std::make_tuple(frames, decoder_steps, alignment, num_beams, cache_steps);
    auto * entry = graphs_.find(key);
    if (!entry) { graphs_.put(key, std::make_unique<Graphs>(assets_, weights_, execution_, frames, decoder_steps, alignment ? alignment_weights_.get() : nullptr, num_beams, cache_steps)); entry = graphs_.find(key); }
    auto & g = **entry;
    std::vector<float> input(static_cast<size_t>(frames * 8 * 128), 0);
    for (int64_t t = 0; t < valid; ++t) for (int64_t m = 0; m < 128; ++m)
        input[static_cast<size_t>(t * 128 + m)] = mel.values[static_cast<size_t>(m * mel.frames + t)];
    core::write_tensor_f32(g.features, input);
    std::vector<int32_t> positions(static_cast<size_t>(frames));
    std::iota(positions.begin(), positions.end(), 0);
    core::write_tensor_i32(g.encoder_positions, positions);
    for (size_t i = 0; i < 3; ++i) {
        const int64_t stride = int64_t{1} << (i + 1);
        std::vector<int32_t> mask(static_cast<size_t>(frames * 8 / stride), 0);
        std::fill_n(mask.begin(), (valid + stride - 1) / stride, 1);
        core::write_tensor_i32(g.keep[i], mask);
    }
    const float neg_inf = -std::numeric_limits<float>::infinity();
    std::vector<float> mask(static_cast<size_t>(frames * frames), neg_inf);
    std::vector<float> memory_mask(static_cast<size_t>(frames), neg_inf);
    std::fill_n(memory_mask.begin(), (valid + 7) / 8, 0);
    for (int64_t q = 0; q < frames; ++q) std::copy(memory_mask.begin(), memory_mask.end(), mask.begin() + q * frames);
    core::write_tensor_f16(g.encoder_mask, mask);
    std::vector<float> cross_mask(static_cast<size_t>(num_beams * decoder_steps * frames));
    for (int64_t i = 0; i < num_beams * decoder_steps; ++i) std::copy(memory_mask.begin(), memory_mask.end(), cross_mask.begin() + i * frames);
    if (decoder_steps > 0) core::write_tensor_f16(g.cross_mask, cross_mask);
    if (alignment) {
        std::vector<float> valid_mask(static_cast<size_t>(frames * 8), 0);
        std::fill_n(valid_mask.begin(), valid, 1.0f);
        core::write_tensor_f32(g.alignment_mask, valid_mask);
        core::write_tensor_f32(g.inverse_count, {1.0f / static_cast<float>(valid * assets_.config.boundary_width)});
    }
    g.owner.compute();
    for (auto * list : {&g.keys, &g.values}) for (auto t : *list) ggml_backend_tensor_memset(t.tensor, 0, 0, ggml_nbytes(t.tensor));
    return g;
}

std::vector<float> Pipeline::evaluate(const std::vector<float> & samples, const std::vector<int32_t> & tokens) {
    const int64_t cache_steps = assets_.config.context_length;
    if (tokens.empty() || tokens.size() > static_cast<size_t>(cache_steps))
        throw std::runtime_error("Cohere Transcribe 2.0 decoder sequence exceeds checkpoint context length");
    auto & g = encode(samples, static_cast<int64_t>(tokens.size()));
    core::write_tensor_i32(g.token, tokens);
    std::vector<int32_t> positions(tokens.size());
    std::iota(positions.begin(), positions.end(), 0);
    core::write_tensor_i32(g.position, positions);
    core::write_tensor_i32(g.slot, positions);
    std::vector<float> mask(tokens.size() * static_cast<size_t>(cache_steps), -std::numeric_limits<float>::infinity());
    for (size_t i = 0; i < tokens.size(); ++i) std::fill_n(mask.begin() + i * cache_steps, i + 1, 0);
    core::write_tensor_f16(g.causal_mask, mask);
    g.owner.compute(g.decode);
    std::vector<float> logits;
    core::read_tensor_f32_into(g.logits.tensor, logits);
    return logits;
}

std::vector<float> Pipeline::evaluate(const std::vector<float> & samples,
    const std::vector<std::vector<int32_t>> & tokens, const std::vector<int32_t> & final_parents) {
    const int64_t beams = static_cast<int64_t>(tokens.size());
    if (beams < 2 || final_parents.size() != tokens.size() || tokens.front().empty())
        throw std::runtime_error("Cohere beam evaluation requires equally sized sequences and parent rows");
    const int64_t steps = static_cast<int64_t>(tokens.front().size());
    for (size_t row = 0; row < tokens.size(); ++row)
        if (tokens[row].size() != static_cast<size_t>(steps) || final_parents[row] < 0 || final_parents[row] >= beams)
            throw std::runtime_error("Cohere beam evaluation input shape or parent row is invalid");
    if (steps > assets_.config.context_length) throw std::runtime_error("Cohere beam evaluation exceeds checkpoint context length");
    const auto capacity = std::min(assets_.config.context_length, (steps + 31) / 32 * 32);
    auto & g = encode(samples, 1, false, beams, capacity);
    std::vector<int32_t> rows(tokens.size()), ids(tokens.size()), slots(tokens.size());
    std::iota(rows.begin(), rows.end(), 0);
    std::vector<float> mask(static_cast<size_t>(beams * capacity), -std::numeric_limits<float>::infinity());
    for (int64_t step = 0; step < steps; ++step) {
        for (size_t row = 0; row < tokens.size(); ++row) {
            ids[row] = tokens[row][static_cast<size_t>(step)];
            slots[row] = static_cast<int32_t>(row * capacity + step);
            mask[row * capacity + step] = 0;
        }
        core::write_tensor_i32(g.token, ids);
        core::write_tensor_i32(g.position, {static_cast<int32_t>(step)});
        core::write_tensor_i32(g.slot, slots);
        core::write_tensor_i32(g.parents, step + 1 == steps ? final_parents : rows);
        core::write_tensor_f16(g.causal_mask, mask);
        g.owner.compute(g.decode);
    }
    std::vector<float> logits;
    core::read_tensor_f32_into(g.logits.tensor, logits);
    return logits;
}

AlignmentLogits Pipeline::alignment_logits(const std::vector<float> & samples) {
    auto & g = encode(samples, 0, true);
    AlignmentLogits result;
    result.mel_frames = static_cast<int64_t>(samples.size()) / 160;
    core::read_tensor_f32_into(g.ctc_logits.tensor, result.ctc);
    result.ctc.resize(static_cast<size_t>((result.mel_frames + 7) / 8 * assets_.config.alignment_vocab_size));
    core::read_tensor_f32_into(g.boundary_logits.tensor, result.boundaries);
    result.boundaries.resize(static_cast<size_t>(result.mel_frames * 2));
    return result;
}

std::vector<int32_t> Pipeline::beam_transcribe(const std::vector<float> & samples,
    const std::vector<int32_t> & prompt, int64_t max_tokens, int64_t beams,
    float length_penalty, AlignmentLogits * alignment) {
    const int64_t capacity = std::min(assets_.config.context_length,
        (static_cast<int64_t>(prompt.size()) + max_tokens + 31) / 32 * 32);
    auto & g = encode(samples, 1, alignment != nullptr, beams, capacity);
    if (alignment) {
        alignment->mel_frames = static_cast<int64_t>(samples.size()) / 160;
        core::read_tensor_f32_into(g.ctc_logits.tensor, alignment->ctc);
        alignment->ctc.resize(static_cast<size_t>((alignment->mel_frames + 7) / 8 * assets_.config.alignment_vocab_size));
        core::read_tensor_f32_into(g.boundary_logits.tensor, alignment->boundaries);
        alignment->boundaries.resize(static_cast<size_t>(alignment->mel_frames * 2));
    }
    const size_t count = static_cast<size_t>(beams), vocab = static_cast<size_t>(assets_.config.vocab_size);
    std::vector<int32_t> parent_rows(count), tokens(count), slots(count);
    std::iota(parent_rows.begin(), parent_rows.end(), 0);
    std::vector<float> mask(count * static_cast<size_t>(capacity), -std::numeric_limits<float>::infinity()), logits;
    const auto run_step = [&](int64_t position) {
        core::write_tensor_i32(g.token, tokens);
        core::write_tensor_i32(g.position, {static_cast<int32_t>(position)});
        for (size_t row = 0; row < count; ++row) {
            slots[row] = static_cast<int32_t>(row * capacity + position);
            std::fill_n(mask.begin() + row * capacity, position + 1, 0.0f);
        }
        core::write_tensor_i32(g.slot, slots);
        core::write_tensor_i32(g.parents, parent_rows);
        core::write_tensor_f16(g.causal_mask, mask);
        g.owner.compute(g.decode);
    };
    for (size_t i = 0; i < prompt.size(); ++i) {
        std::fill(tokens.begin(), tokens.end(), prompt[i]);
        run_step(static_cast<int64_t>(i));
    }
    core::read_tensor_f32_into(g.logits.tensor, logits);
    struct Beam {
        std::vector<int32_t> tokens;
        float score = 0.0f;
        int64_t length = 0;
    };
    struct Candidate { size_t parent; int32_t token; float score; };
    const auto normalized = [&](const Beam & beam) {
        return static_cast<double>(beam.score) / std::pow(static_cast<double>(std::max<int64_t>(1, beam.length)), length_penalty);
    };
    const auto better = [&](const Beam & a, const Beam & b) { return normalized(a) > normalized(b); };
    std::vector<Beam> active(1), finished;
    std::vector<Candidate> candidates;
    std::vector<float> scores(vocab);
    sampling::HfSamplerScratch scratch;
    scratch.reserve_vocab(vocab);
    const int64_t top_k = std::min<int64_t>(2 * beams, static_cast<int64_t>(vocab));
    candidates.reserve(count * static_cast<size_t>(top_k));
    for (int64_t generated = 1; generated <= max_tokens && !active.empty(); ++generated) {
        candidates.clear();
        for (size_t row = 0; row < active.size(); ++row) {
            std::copy_n(logits.begin() + row * vocab, vocab, scores.begin());
            const float maximum = *std::max_element(scores.begin(), scores.end());
            float sum = 0;
            for (float score : scores) sum += std::exp(score - maximum);
            const float log_sum = maximum + std::log(sum);
            if (!std::isfinite(log_sum)) throw std::runtime_error("Cohere beam search received non-finite logits");
            sampling::HfLogitsProcessor::apply_top_k(scores, top_k, 1, scratch);
            for (size_t id = 0; id < vocab; ++id) if (std::isfinite(scores[id]))
                candidates.push_back({row, static_cast<int32_t>(id), active[row].score + (scores[id] - log_sum)});
        }
        std::sort(candidates.begin(), candidates.end(), [](const Candidate & a, const Candidate & b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.token != b.token) return a.token < b.token;
            return a.parent < b.parent;
        });
        std::vector<Beam> next;
        next.reserve(count);
        for (size_t rank = 0; rank < std::min(candidates.size(), static_cast<size_t>(top_k)); ++rank) {
            const auto & candidate = candidates[rank];
            auto beam = active[candidate.parent];
            beam.score = candidate.score;
            beam.length = generated;
            if (candidate.token == assets_.config.eos) {
                if (rank < count) finished.push_back(std::move(beam));
            } else if (next.size() < count) {
                const auto row = next.size();
                parent_rows[row] = static_cast<int32_t>(candidate.parent);
                tokens[row] = candidate.token;
                beam.tokens.push_back(candidate.token);
                next.push_back(std::move(beam));
            }
        }
        std::stable_sort(finished.begin(), finished.end(), better);
        if (finished.size() > count) finished.resize(count);
        active = std::move(next);
        if (generated == max_tokens) break;
        if (finished.size() == count && !active.empty()) {
            const float best_score = std::max_element(active.begin(), active.end(), [](const Beam & a, const Beam & b) {
                return a.score < b.score;
            })->score;
            // Match the default Hugging Face early_stopping=false heuristic.
            const double attainable = static_cast<double>(best_score) / std::pow(static_cast<double>(generated), length_penalty);
            if (normalized(finished.back()) >= attainable) { active.clear(); break; }
        }
        if (active.empty()) break;
        for (size_t row = active.size(); row < count; ++row) {
            parent_rows[row] = parent_rows[0];
            tokens[row] = tokens[0];
        }
        run_step(static_cast<int64_t>(prompt.size()) + generated - 1);
        core::read_tensor_f32_into(g.logits.tensor, logits);
    }
    finished.insert(finished.end(), std::make_move_iterator(active.begin()), std::make_move_iterator(active.end()));
    if (finished.empty()) throw std::runtime_error("Cohere beam search produced no hypothesis");
    const auto best = std::max_element(finished.begin(), finished.end(), [&](const Beam & a, const Beam & b) { return better(b, a); });
    debug::trace_log_scalar("cohere_asr2.num_beams", beams);
    debug::trace_log_scalar("cohere_asr2.beam_score", normalized(*best));
    return best->tokens;
}

std::vector<int32_t> Pipeline::transcribe(const std::vector<float> & samples, const std::vector<int32_t> & prompt, int64_t max_tokens, AlignmentLogits * alignment, int64_t num_beams, float length_penalty) {
    const int64_t cache_steps = assets_.config.context_length;
    if (samples.size() < 320 || samples.size() > 35 * 16000 || prompt.empty() ||
        max_tokens < 1 || static_cast<int64_t>(prompt.size()) + max_tokens > cache_steps)
        throw std::runtime_error("Cohere Transcribe 2.0 requires 20 ms to 35 s chunks and prompt plus generation within checkpoint context length");
    if (num_beams < 1 || num_beams >= assets_.config.vocab_size || !std::isfinite(length_penalty))
        throw std::runtime_error("Cohere beam count must be positive and smaller than the vocabulary; length_penalty must be finite");
    if (num_beams > 1) return beam_transcribe(samples, prompt, max_tokens, num_beams, length_penalty, alignment);
    const int64_t capacity = (std::min)(cache_steps,
        (static_cast<int64_t>(prompt.size()) + max_tokens + 31) / 32 * 32);
    auto & g = encode(samples, 1, alignment != nullptr, 1, capacity);
    if (alignment) {
        alignment->mel_frames = static_cast<int64_t>(samples.size()) / 160;
        core::read_tensor_f32_into(g.ctc_logits.tensor, alignment->ctc);
        alignment->ctc.resize(static_cast<size_t>((alignment->mel_frames + 7) / 8 * assets_.config.alignment_vocab_size));
        core::read_tensor_f32_into(g.boundary_logits.tensor, alignment->boundaries);
        alignment->boundaries.resize(static_cast<size_t>(alignment->mel_frames * 2));
    }
    const float neg_inf = -std::numeric_limits<float>::infinity();
    std::vector<float> causal(static_cast<size_t>(capacity), neg_inf), scores;
    std::vector<int32_t> result;
    int32_t next = 0;
    for (int64_t step = 0; step < static_cast<int64_t>(prompt.size()) + max_tokens - 1; ++step) {
        core::write_tensor_i32(g.token, {step < static_cast<int64_t>(prompt.size()) ? prompt[static_cast<size_t>(step)] : next});
        core::write_tensor_i32(g.position, {static_cast<int32_t>(step)});
        core::write_tensor_i32(g.slot, {static_cast<int32_t>(step)});
        causal[static_cast<size_t>(step)] = 0;
        core::write_tensor_f16(g.causal_mask, causal);
        g.owner.compute(g.decode);
        if (step + 1 < static_cast<int64_t>(prompt.size())) continue;
        core::read_tensor_f32_into(g.logits.tensor, scores);
        next = sampling::HfLogitsProcessor::argmax(scores.data(), assets_.config.vocab_size, "Cohere Transcribe 2.0");
        if (next == assets_.config.eos) return result;
        result.push_back(next);
    }
    debug::trace_log_scalar("cohere_asr2.token_limit", max_tokens);
    return result;
}
}  // namespace engine::models::cohere_asr2
