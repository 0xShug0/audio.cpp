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
    if (positions) {
        const modules::RoPEModule rope({dim, GGML_ROPE_TYPE_NEOX, theta});
        x = positions->shape.rank == 2 ? rope.build_batched(ctx, x, *positions) : rope.build(ctx, x, *positions);
    }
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
// Host beam bookkeeping is shared by single-recording and independent-request
// batching. Parent indices are local to one recording; callers add lane offsets.
class BeamSearch {
    struct Beam { std::vector<int32_t> tokens; float score = 0; int64_t length = 0; int32_t hotword_state = 0; };
    struct Candidate { size_t parent; int32_t token; float score; };
    size_t count_, vocab_;
    int32_t eos_;
    float penalty_;
    const HotwordAutomaton * hotwords_ = nullptr;
    std::vector<Beam> active_{1}, finished_;
    std::vector<Candidate> candidates_;
    std::vector<float> scores_;
    std::vector<int32_t> biased_;
    sampling::HfSamplerScratch scratch_;
    double normalized(const Beam & beam) const {
        return static_cast<double>(beam.score) / std::pow(static_cast<double>(std::max<int64_t>(1, beam.length)), penalty_);
    }
public:
    BeamSearch(int64_t beams, int64_t vocab, int32_t eos, float penalty, const HotwordAutomaton * hotwords = nullptr)
        : count_(static_cast<size_t>(beams)), vocab_(static_cast<size_t>(vocab)), eos_(eos), penalty_(penalty), hotwords_(hotwords), scores_(vocab_) {
        scratch_.reserve_vocab(vocab_);
        candidates_.reserve(count_ * std::min<size_t>(2 * count_, vocab_));
    }
    bool advance(const float * logits, int64_t generated, bool last,
        std::vector<int32_t> & parents, std::vector<int32_t> & tokens) {
        const int64_t top_k = std::min<int64_t>(2 * static_cast<int64_t>(count_), static_cast<int64_t>(vocab_));
        candidates_.clear();
        for (size_t row = 0; row < active_.size(); ++row) {
            std::copy_n(logits + row * vocab_, vocab_, scores_.begin());
            const float maximum = *std::max_element(scores_.begin(), scores_.end());
            float sum = 0;
            for (float score : scores_) sum += std::exp(score - maximum);
            const float log_sum = maximum + std::log(sum);
            if (!std::isfinite(log_sum)) throw std::runtime_error("Cohere beam search received non-finite logits");
            sampling::HfLogitsProcessor::apply_top_k(scores_, top_k, 1, scratch_);
            const int32_t state = active_[row].hotword_state;
            const auto bonus = [&](int32_t token) { return hotwords_ && !hotwords_->empty() ? hotwords_->bonus(state, token) : 0.0f; };
            // A biased start token can sit below the raw top-k; offer it as a
            // candidate with its bonus so beam search can still select it.
            if (hotwords_ && !hotwords_->empty()) {
                hotwords_->biased_tokens(state, biased_);
                for (const auto token : biased_) {
                    if (token < 0 || static_cast<size_t>(token) >= vocab_) continue;
                    const float logit = logits[row * vocab_ + static_cast<size_t>(token)];
                    if (std::isfinite(logit) && !std::isfinite(scores_[static_cast<size_t>(token)]))
                        candidates_.push_back({row, token, active_[row].score + (logit - log_sum) + bonus(token)});
                }
            }
            for (size_t id = 0; id < vocab_; ++id) if (std::isfinite(scores_[id]))
                candidates_.push_back({row, static_cast<int32_t>(id), active_[row].score + (scores_[id] - log_sum) + bonus(static_cast<int32_t>(id))});
        }
        std::sort(candidates_.begin(), candidates_.end(), [](const Candidate & a, const Candidate & b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.token != b.token) return a.token < b.token;
            return a.parent < b.parent;
        });
        std::vector<Beam> next;
        next.reserve(count_);
        for (size_t rank = 0; rank < std::min(candidates_.size(), static_cast<size_t>(top_k)); ++rank) {
            const auto & candidate = candidates_[rank];
            auto beam = active_[candidate.parent];
            beam.score = candidate.score;
            beam.length = generated;
            if (candidate.token == eos_) {
                if (rank < count_) finished_.push_back(std::move(beam));
            } else if (next.size() < count_) {
                const auto row = next.size();
                parents[row] = static_cast<int32_t>(candidate.parent);
                tokens[row] = candidate.token;
                beam.tokens.push_back(candidate.token);
                if (hotwords_) beam.hotword_state = hotwords_->step(active_[candidate.parent].hotword_state, candidate.token);
                next.push_back(std::move(beam));
            }
        }
        std::stable_sort(finished_.begin(), finished_.end(), [&](const Beam & a, const Beam & b) { return normalized(a) > normalized(b); });
        if (finished_.size() > count_) finished_.resize(count_);
        active_ = std::move(next);
        if (last) return true;
        if (finished_.size() == count_ && !active_.empty()) {
            const float best_score = std::max_element(active_.begin(), active_.end(), [](const Beam & a, const Beam & b) { return a.score < b.score; })->score;
            const double attainable = static_cast<double>(best_score) / std::pow(static_cast<double>(generated), penalty_);
            if (normalized(finished_.back()) >= attainable) { active_.clear(); return true; }
        }
        if (active_.empty()) return true;
        for (size_t row = active_.size(); row < count_; ++row) { parents[row] = parents[0]; tokens[row] = tokens[0]; }
        return false;
    }
    std::vector<int32_t> finish() {
        finished_.insert(finished_.end(), std::make_move_iterator(active_.begin()), std::make_move_iterator(active_.end()));
        if (finished_.empty()) throw std::runtime_error("Cohere beam search produced no hypothesis");
        const auto best = std::max_element(finished_.begin(), finished_.end(), [&](const Beam & a, const Beam & b) { return normalized(a) < normalized(b); });
        debug::trace_log_scalar("cohere_asr2.beam_score", normalized(*best));
        return best->tokens;
    }
};
}  // namespace

struct Pipeline::Graphs {
    core::PreparedGraph owner;
    core::PreparedGraph::GraphId decode;
    TensorValue features, encoder_positions, encoder_mask, encoded, token, position, slot, causal_mask, cross_mask, logits;
    std::vector<TensorValue> keep, keys, values, cross_keys, cross_values;
    TensorValue alignment_mask, inverse_count, ctc_logits, boundary_logits, parents;
    int64_t frames, cache_steps;

    Graphs(const Assets & a, const Weights & w, core::ExecutionContext & execution, int64_t frames, int64_t decoder_steps, const AlignmentWeights * alignment, int64_t beams, int64_t capacity, int64_t batch = 1)
        : owner(execution, {"cohere_asr2", 32 * 1024 * 1024, 65536, 1024 * 1024}), frames(frames), cache_steps(capacity ? capacity : a.config.context_length) {
        const auto & c = a.config;
        const int64_t lanes = batch * beams;
        auto & state = owner.persistent_build_context();
        features = core::make_tensor(state, GGML_TYPE_F32, TensorShape::from_dims({batch, frames * 8, 128}));
        encoder_positions = core::make_tensor(state, GGML_TYPE_I32, TensorShape::from_dims({frames}));
        encoder_mask = core::make_tensor(state, GGML_TYPE_F16, TensorShape::from_dims({batch, 1, frames, frames}));
        for (const auto size : {frames * 4, frames * 2, frames})
            keep.push_back(core::make_tensor(state, GGML_TYPE_I32, TensorShape::from_dims({batch, size})));
        if (decoder_steps > 0) {
            token = core::make_tensor(state, GGML_TYPE_I32, TensorShape::from_dims({lanes, decoder_steps}));
            position = core::make_tensor(state, GGML_TYPE_I32, batch > 1 ? TensorShape::from_dims({lanes, decoder_steps}) : TensorShape::from_dims({decoder_steps}));
            slot = core::make_tensor(state, GGML_TYPE_I32, TensorShape::from_dims({lanes > 1 ? lanes : decoder_steps}));
            if (beams > 1) parents = core::make_tensor(state, GGML_TYPE_I32, TensorShape::from_dims({lanes}));
            causal_mask = core::make_tensor(state, GGML_TYPE_F16, TensorShape::from_dims({lanes, 1, decoder_steps, cache_steps}));
            cross_mask = core::make_tensor(state, GGML_TYPE_F16, TensorShape::from_dims({lanes, 1, decoder_steps, frames}));
            for (int64_t i = 0; i < c.decoder_layers; ++i) {
                keys.push_back(core::make_tensor(state, GGML_TYPE_F32, TensorShape::from_dims({lanes, cache_steps, c.decoder_kv_heads, c.head_dim})));
                values.push_back(core::make_tensor(state, GGML_TYPE_F32, keys.back().shape));
                cross_keys.push_back(core::make_tensor(state, GGML_TYPE_F32, TensorShape::from_dims({lanes, frames, c.decoder_heads, c.head_dim})));
                cross_values.push_back(core::make_tensor(state, GGML_TYPE_F32, cross_keys.back().shape));
            }
        }
        if (alignment) {
            alignment_mask = core::make_tensor(state, GGML_TYPE_F32, TensorShape::from_dims({batch, 1, frames * 8}));
            inverse_count = core::make_tensor(state, GGML_TYPE_F32, TensorShape::from_dims({batch, 1, 1}));
        }
        owner.allocate_persistent();
        auto & ctx = owner.build_context();
        auto x = core::reshape_tensor(ctx, features, TensorShape::from_dims({batch, 1, frames * 8, 128}));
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
        x = core::reshape_tensor(ctx, x, TensorShape::from_dims({batch, frames, 4096}));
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
                    if (batch == 1) {
                        k = modules::RepeatModule({cross_keys[i].shape}).build(ctx, k);
                        v = modules::RepeatModule({cross_values[i].shape}).build(ctx, v);
                    } else {
                        // Repeat each recording's memory within its own beam group.
                        for (auto * value : {&k, &v}) {
                            *value = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, *value),
                                TensorShape::from_dims({batch, 1, frames, c.decoder_heads * c.head_dim}));
                            *value = modules::RepeatModule({TensorShape::from_dims({batch, beams, frames, c.decoder_heads * c.head_dim})}).build(ctx, *value);
                            *value = core::reshape_tensor(ctx, *value, cross_keys[i].shape);
                        }
                    }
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
                    const auto flat_keys = core::reshape_tensor(ctx, keys[i], TensorShape::from_dims({lanes, elements}));
                    const auto flat_values = core::reshape_tensor(ctx, values[i], TensorShape::from_dims({lanes, elements}));
                    auto selected_keys = modules::EmbeddingModule({lanes, elements}).build(ctx, parents, flat_keys);
                    auto selected_values = modules::EmbeddingModule({lanes, elements}).build(ctx, parents, flat_values);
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
    : assets_(a), weights_(w), execution_(execution), graphs_(2), batch_graphs_(2) {}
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

Pipeline::Graphs & Pipeline::encode_batch(const std::vector<BatchItem> & items, int64_t beams, int64_t capacity, bool decode) {
    if (items.empty()) throw std::runtime_error("Cohere native batch must not be empty");
    const int64_t batch = static_cast<int64_t>(items.size());
    int64_t frames = 0;
    bool alignment = !decode; // Encoder-only batches explicitly request alignment.
    for (const auto & item : items) {
        if (item.samples.size() < 320 || item.samples.size() > 35 * 16000)
            throw std::runtime_error("Cohere Transcribe 2.0 requires 20 ms to 35 s chunks");
        frames = std::max(frames, ((static_cast<int64_t>(item.samples.size()) / 160 + 7) / 8 + 31) / 32 * 32);
        alignment |= item.timestamps;
    }
    if (alignment && !alignment_weights_) alignment_weights_ = load_alignment_weights(assets_, execution_);
    const auto key = std::make_tuple(batch, frames, beams, alignment, decode, capacity);
    auto * entry = batch_graphs_.find(key);
    if (!entry) {
        batch_graphs_.put(key, std::make_unique<Graphs>(assets_, weights_, execution_, frames, decode ? 1 : 0,
            alignment ? alignment_weights_.get() : nullptr, beams, capacity, batch));
        entry = batch_graphs_.find(key);
    }
    auto & g = **entry;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    std::vector<float> input(static_cast<size_t>(batch * frames * 8 * 128), 0);
    std::vector<float> mask(static_cast<size_t>(batch * frames * frames), neg_inf);
    std::vector<float> cross(decode ? static_cast<size_t>(batch * beams * frames) : 0, neg_inf);
    std::vector<float> valid_mask, inverse_count;
    if (alignment) { valid_mask.resize(static_cast<size_t>(batch * frames * 8), 0); inverse_count.resize(items.size()); }
    std::vector<std::vector<int32_t>> keep(3);
    for (size_t stage = 0; stage < 3; ++stage) keep[stage].resize(static_cast<size_t>(batch * frames * 8 / (int64_t{1} << (stage + 1))), 0);
    for (size_t row = 0; row < items.size(); ++row) {
        const auto & samples = items[row].samples;
        const auto mel = assets_.frontend->extract_mono(samples, {true, audio::ValidFrameRule::FloorHops}, execution_.config().threads);
        const int64_t valid = static_cast<int64_t>(samples.size()) / 160;
        for (int64_t t = 0; t < valid; ++t) for (int64_t m = 0; m < 128; ++m)
            input[row * static_cast<size_t>(frames * 8 * 128) + static_cast<size_t>(t * 128 + m)] = mel.values[static_cast<size_t>(m * mel.frames + t)];
        for (size_t stage = 0; stage < 3; ++stage) {
            const int64_t stride = int64_t{1} << (stage + 1);
            std::fill_n(keep[stage].begin() + row * static_cast<size_t>(frames * 8 / stride), (valid + stride - 1) / stride, 1);
        }
        for (int64_t q = 0; q < frames; ++q)
            std::fill_n(mask.begin() + (row * static_cast<size_t>(frames) + static_cast<size_t>(q)) * frames, (valid + 7) / 8, 0.0f);
        if (decode) {
            for (int64_t beam = 0; beam < beams; ++beam)
                std::fill_n(cross.begin() + (row * static_cast<size_t>(beams) + static_cast<size_t>(beam)) * frames, (valid + 7) / 8, 0.0f);
        }
        if (alignment) {
            std::fill_n(valid_mask.begin() + row * static_cast<size_t>(frames * 8), valid, 1.0f);
            inverse_count[row] = 1.0f / static_cast<float>(valid * assets_.config.boundary_width);
        }
    }
    std::vector<int32_t> positions(static_cast<size_t>(frames));
    std::iota(positions.begin(), positions.end(), 0);
    core::write_tensor_f32(g.features, input);
    core::write_tensor_i32(g.encoder_positions, positions);
    core::write_tensor_f16(g.encoder_mask, mask);
    for (size_t stage = 0; stage < 3; ++stage) core::write_tensor_i32(g.keep[stage], keep[stage]);
    if (decode) core::write_tensor_f16(g.cross_mask, cross);
    if (alignment) { core::write_tensor_f32(g.alignment_mask, valid_mask); core::write_tensor_f32(g.inverse_count, inverse_count); }
    g.owner.compute();
    for (auto * list : {&g.keys, &g.values}) for (auto tensor : *list)
        ggml_backend_tensor_memset(tensor.tensor, 0, 0, ggml_nbytes(tensor.tensor));
    return g;
}

std::vector<AlignmentLogits> Pipeline::read_batch_alignment(Graphs & g, const std::vector<BatchItem> & items, bool decode) {
    std::vector<AlignmentLogits> results(items.size());
    if (decode && std::none_of(items.begin(), items.end(), [](const BatchItem & item) { return item.timestamps; })) return results;
    std::vector<float> ctc, boundaries;
    core::read_tensor_f32_into(g.ctc_logits.tensor, ctc);
    core::read_tensor_f32_into(g.boundary_logits.tensor, boundaries);
    for (size_t row = 0; row < items.size(); ++row) if (!decode || items[row].timestamps) {
        auto & result = results[row];
        result.mel_frames = static_cast<int64_t>(items[row].samples.size()) / 160;
        const auto start = ctc.begin() + row * static_cast<size_t>(g.frames * assets_.config.alignment_vocab_size);
        result.ctc.assign(start, start + (result.mel_frames + 7) / 8 * assets_.config.alignment_vocab_size);
        const auto boundary = boundaries.begin() + row * static_cast<size_t>(g.frames * 8 * 2);
        result.boundaries.assign(boundary, boundary + result.mel_frames * 2);
    }
    return results;
}

std::vector<AlignmentLogits> Pipeline::alignment_batch(const std::vector<BatchItem> & items) {
    auto & g = encode_batch(items, 1, 0, false);
    return read_batch_alignment(g, items, false);
}

void Pipeline::transcribe_batch(const std::vector<BatchItem> & items, int64_t beams,
    const std::function<void(size_t, std::vector<int32_t>, AlignmentLogits)> & on_result) {
    const auto & c = assets_.config;
    if (items.empty() || beams < 1 || beams >= c.vocab_size)
        throw std::runtime_error("Cohere native batch requires requests and a valid beam count");
    int64_t capacity = 0;
    for (const auto & item : items) {
        if (item.prompt.empty() || item.max_tokens < 1 || item.max_tokens > c.context_length ||
            static_cast<int64_t>(item.prompt.size()) > c.context_length - item.max_tokens || !std::isfinite(item.length_penalty))
            throw std::runtime_error("Cohere batch prompt plus generation must fit checkpoint context; length_penalty must be finite");
        capacity = std::max(capacity, (std::min)(c.context_length, (static_cast<int64_t>(item.prompt.size()) + item.max_tokens + 31) / 32 * 32));
    }
    auto & g = encode_batch(items, beams, capacity, true);
    auto alignment = read_batch_alignment(g, items, true);
    const size_t lanes = items.size() * static_cast<size_t>(beams), vocab = static_cast<size_t>(c.vocab_size);
    std::vector<int32_t> tokens(lanes), positions(lanes), slots(lanes), parents(lanes);
    std::iota(parents.begin(), parents.end(), 0);
    std::vector<float> mask(lanes * static_cast<size_t>(capacity), -std::numeric_limits<float>::infinity()), logits;
    std::vector<bool> done(items.size(), false);
    std::vector<std::vector<int32_t>> result(items.size());
    std::vector<std::unique_ptr<BeamSearch>> searches(items.size());
    std::vector<int32_t> hotword_states(items.size(), 0);
    if (beams > 1) for (size_t row = 0; row < items.size(); ++row)
        searches[row] = std::make_unique<BeamSearch>(beams, c.vocab_size, c.eos, items[row].length_penalty, items[row].hotwords.get());
    size_t remaining = items.size();
    std::vector<int32_t> local_parents(static_cast<size_t>(beams)), local_tokens(static_cast<size_t>(beams));
    for (int64_t step = 0; remaining; ++step) {
        for (size_t row = 0; row < items.size(); ++row) {
            const auto & item = items[row];
            for (int64_t beam = 0; beam < beams; ++beam) {
                const size_t lane = row * static_cast<size_t>(beams) + static_cast<size_t>(beam);
                // Retired lanes write only their own last valid slot, with a finite attention row.
                positions[lane] = done[row] ? positions[lane] : static_cast<int32_t>(step);
                slots[lane] = static_cast<int32_t>(lane * capacity + positions[lane]);
                mask[lane * capacity + positions[lane]] = 0;
                if (step < static_cast<int64_t>(item.prompt.size())) tokens[lane] = item.prompt[static_cast<size_t>(step)];
            }
        }
        core::write_tensor_i32(g.token, tokens);
        if (items.size() == 1) core::write_tensor_i32(g.position, {static_cast<int32_t>(step)});
        else core::write_tensor_i32(g.position, positions);
        core::write_tensor_i32(g.slot, slots);
        if (beams > 1) core::write_tensor_i32(g.parents, parents);
        core::write_tensor_f16(g.causal_mask, mask);
        g.owner.compute(g.decode);
        core::read_tensor_f32_into(g.logits.tensor, logits);
        for (size_t row = 0; row < items.size(); ++row) {
            const auto & item = items[row];
            if (done[row] || step + 1 < static_cast<int64_t>(item.prompt.size())) continue;
            const int64_t generated = step + 2 - static_cast<int64_t>(item.prompt.size());
            const size_t offset = row * static_cast<size_t>(beams);
            bool complete;
            if (beams == 1) {
                float * row_scores = logits.data() + offset * vocab;
                const auto * policy = items[row].hotwords.get();
                if (policy && !policy->empty()) policy->apply(hotword_states[row], row_scores, vocab);
                const auto next = sampling::HfLogitsProcessor::argmax(row_scores, vocab, "Cohere Transcribe 2.0 batch");
                if (next != c.eos) {
                    result[row].push_back(next);
                    if (policy) hotword_states[row] = policy->step(hotword_states[row], next);
                }
                tokens[offset] = next;
                complete = next == c.eos || generated == item.max_tokens;
                if (generated == item.max_tokens && next != c.eos) debug::trace_log_scalar("cohere_asr2.token_limit", item.max_tokens);
            } else {
                complete = searches[row]->advance(logits.data() + offset * vocab, generated, generated == item.max_tokens, local_parents, local_tokens);
                for (int64_t beam = 0; beam < beams; ++beam) {
                    parents[offset + static_cast<size_t>(beam)] = static_cast<int32_t>(offset) + local_parents[static_cast<size_t>(beam)];
                    tokens[offset + static_cast<size_t>(beam)] = local_tokens[static_cast<size_t>(beam)];
                }
                if (complete) result[row] = searches[row]->finish();
            }
            if (complete) {
                done[row] = true;
                --remaining;
                on_result(row, std::move(result[row]), std::move(alignment[row]));
            }
        }
    }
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
    float length_penalty, AlignmentLogits * alignment, const HotwordAutomaton * hotwords) {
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
    BeamSearch search(beams, static_cast<int64_t>(vocab), assets_.config.eos, length_penalty, hotwords);
    for (int64_t generated = 1; generated <= max_tokens; ++generated) {
        if (search.advance(logits.data(), generated, generated == max_tokens, parent_rows, tokens)) break;
        run_step(static_cast<int64_t>(prompt.size()) + generated - 1);
        core::read_tensor_f32_into(g.logits.tensor, logits);
    }
    debug::trace_log_scalar("cohere_asr2.num_beams", beams);
    return search.finish();
}

std::vector<int32_t> Pipeline::transcribe(const std::vector<float> & samples, const std::vector<int32_t> & prompt, int64_t max_tokens, AlignmentLogits * alignment, int64_t num_beams, float length_penalty, const HotwordAutomaton * hotwords) {
    const int64_t cache_steps = assets_.config.context_length;
    if (samples.size() < 320 || samples.size() > 35 * 16000 || prompt.empty() ||
        max_tokens < 1 || static_cast<int64_t>(prompt.size()) + max_tokens > cache_steps)
        throw std::runtime_error("Cohere Transcribe 2.0 requires 20 ms to 35 s chunks and prompt plus generation within checkpoint context length");
    if (num_beams < 1 || num_beams >= assets_.config.vocab_size || !std::isfinite(length_penalty))
        throw std::runtime_error("Cohere beam count must be positive and smaller than the vocabulary; length_penalty must be finite");
    if (num_beams > 1) return beam_transcribe(samples, prompt, max_tokens, num_beams, length_penalty, alignment, hotwords);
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
    int32_t next = 0, hotword_state = 0;
    for (int64_t step = 0; step < static_cast<int64_t>(prompt.size()) + max_tokens - 1; ++step) {
        core::write_tensor_i32(g.token, {step < static_cast<int64_t>(prompt.size()) ? prompt[static_cast<size_t>(step)] : next});
        core::write_tensor_i32(g.position, {static_cast<int32_t>(step)});
        core::write_tensor_i32(g.slot, {static_cast<int32_t>(step)});
        causal[static_cast<size_t>(step)] = 0;
        core::write_tensor_f16(g.causal_mask, causal);
        g.owner.compute(g.decode);
        if (step + 1 < static_cast<int64_t>(prompt.size())) continue;
        core::read_tensor_f32_into(g.logits.tensor, scores);
        if (hotwords && !hotwords->empty())
            hotwords->apply(hotword_state, scores.data(), static_cast<size_t>(assets_.config.vocab_size));
        next = sampling::HfLogitsProcessor::argmax(scores.data(), assets_.config.vocab_size, "Cohere Transcribe 2.0");
        if (next == assets_.config.eos) return result;
        result.push_back(next);
        if (hotwords) hotword_state = hotwords->step(hotword_state, next);
    }
    debug::trace_log_scalar("cohere_asr2.token_limit", max_tokens);
    return result;
}
}  // namespace engine::models::cohere_asr2
