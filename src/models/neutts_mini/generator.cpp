#include "engine/models/neutts_mini/generator.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/modules/conditioning_modules.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/optimizations/fast_kv_modules.h"
#include "engine/framework/modules/positional_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/runtime/errors.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <random>

namespace engine::models::neutts_mini {

using core::TensorShape;
using core::TensorValue;

namespace {
constexpr int schedule[] = {0, 1, 2, 3, 4, 5, 3, 4, 5, 6, 7, 8};
constexpr int block_size = 64;
constexpr int short_context = 256;
constexpr int short_block = 16;
} // namespace

Backbone::Backbone(const core::ExecutionContext & e, const BackboneWeights & weights, int capacity)
    : weights_(weights), graph_(e, {"mini.ar", 24 << 20, 4096, 1 << 20}) {
    std::vector<TensorValue> keys, values;
    // Repeated layers share their weights but each application has its own KV history.
    for (size_t i = 0; i < std::size(schedule); ++i) {
        for (auto * list : {&keys, &values}) {
            auto t = core::make_tensor(graph_.persistent_build_context(), GGML_TYPE_F16,
                                       TensorShape::from_dims({2, capacity, 8, 64}));
            ggml_set_input(t.tensor);
            list->push_back(t);
        }
    }
    graph_.allocate_persistent();
    runtime::TransformerKVCacheOptions options;
    options.allow_f16_storage = true;
    options.lazy_import_scratch = true;
    cache_ = runtime::TransformerBatchedKVCache(capacity, 2, 512, std::move(keys), std::move(values), options);
    // Keep cache views near the populated prefix. All variants share the
    // same persistent K/V tensors and are prepared once per session.
    for (int context = std::min(128, capacity);; context = std::min(context * 2, capacity)) {
        auto & bucket = decode_.emplace_back();
        bucket.context = context;
        const auto label = std::to_string(context);
        if (decode_.size() > 1) bucket.single.id = graph_.add_graph("decode_" + label);
        bucket.single.mode = Mode::Decode;
        bucket.with_boundary.id = graph_.add_graph("boundary_" + label);
        bucket.with_boundary.mode = Mode::Decode;
        build(graph_, bucket.single, 2, context);
        build(graph_, bucket.with_boundary, 4, context);
        if (context == capacity) break;
    }
    auto prepare = [&](std::array<Prefill, 2> & groups, int context, int bulk) {
        for (int lane = 0; lane < 2; ++lane) {
            const auto prefix = "prefill_" + std::to_string(lane) + "_" + std::to_string(context) + "_";
            auto add = [&](Step & step, int width) {
                step.id = graph_.add_graph(prefix + std::to_string(width));
                step.mode = lane == 1 ? Mode::Text : Mode::Voice;
                build(graph_, step, width, context);
            };
            add(groups[lane].single, 1);
            add(groups[lane].few, 4);
            add(groups[lane].bulk, bulk);
        }
    };
    prepare(prefill_, capacity, block_size);
    if (capacity > short_context) prepare(short_prefill_, short_context, short_block);
    graph_.allocate();
    reset();
}

void Backbone::reset() {
    cache_.clear_on_backend();
    text_prefix_.clear();
}

void Backbone::prefill_text(const std::vector<int32_t> & ids, float * condition) {
    size_t common = 0;
    while (common < ids.size() && common < text_prefix_.size() && ids[common] == text_prefix_[common]) ++common;
    // Retain whole prepared blocks so the remaining rows keep the same column
    // positions and arithmetic as an uncached prefill.
    common -= common % (common > short_context ? block_size : short_block);
    cache_.truncate(common);
    text_prefix_.clear();
    std::vector<InputToken> suffix;
    for (size_t i = common; i < ids.size(); ++i) suffix.push_back({ids[i]});
    suffix.push_back({InputToken::bos});
    prefill(1, suffix.data(), suffix.size(), condition);
    text_prefix_ = ids;
}

void Backbone::build(core::PreparedGraph & owner, Step & step, int count, int64_t context) {
    const bool alignment = step.mode == Mode::Alignment;
    const bool paired = step.mode == Mode::Decode;
    const int lane = step.mode == Mode::Text ? 1 : 0;
    auto & ctx = owner.build_context();
    ctx.elide_identity_reshapes = true;
    auto * g = ctx.ggml;
    auto input = [&](ggml_type type, TensorShape shape) {
        auto t = core::make_tensor(ctx, type, shape);
        ggml_set_input(t.tensor);
        return t;
    };
    step.ids = input(GGML_TYPE_I32, TensorShape::from_dims({1, count}));
    step.frames = input(GGML_TYPE_F32, TensorShape::from_dims({1, count, 96}));
    if (!paired)
        step.offsets = input(GGML_TYPE_F32, TensorShape::from_dims({1, count, 512}));
    step.positions = input(GGML_TYPE_I32, TensorShape::from_dims({count}));
    if (!alignment)
        step.rows = input(GGML_TYPE_I32, TensorShape::from_dims({count}));
    step.mask = input(alignment ? GGML_TYPE_F32 : GGML_TYPE_F16,
                      TensorShape::from_dims({paired ? 2 : 1, 1, paired ? count / 2 : count, context}));
    auto x = modules::EmbeddingModule({4183, 512}).build(ctx, step.ids, weights_.embedding);
    auto f = modules::LinearModule({96, 512, false}).build(ctx, step.frames, weights_.frame);
    x.tensor = ggml_add(g, x.tensor, f.tensor);
    if (!paired)
        x.tensor = ggml_add(g, x.tensor, step.offsets.tensor);
    const modules::LayerNormModule norm({512, 1e-5f, true, true});
    const modules::RoPEModule rope({64, GGML_ROPE_TYPE_NEOX});
    const modules::TransposeModule heads({{0, 2, 1, 3}, 4});
    const modules::FastKVSetRowsModule append;
    const modules::ScaledDotProductAttentionModule attention(
        {64, modules::ScaledDotProductAttentionLowering::FlashPreserveViews});
    const modules::FeedForwardModule ffn({512, 2048, false, modules::GeluApproximation::Tanh});
    TensorValue start;
    for (size_t i = 0; i < std::size(schedule); ++i) {
        const auto & w = weights_.layers[schedule[i]];
        if (i == 6)
            start = x;
        auto h = norm.build(ctx, x, w.before_attention);
        auto packed = modules::LinearModule({512, 1536, false}).build(ctx, h, w.qkv);
        // Q and K use the same positions and rotation. Rotate their heads in
        // one operation, as upstream does, without materializing two inputs.
        auto qkv = core::reshape_tensor(ctx, packed, TensorShape::from_dims({1, count, 24, 64}));
        auto qk = rope.build(ctx, modules::SliceModule({2, 0, 16}).build(ctx, qkv), step.positions);
        auto q = modules::SliceModule({2, 0, 8}).build(ctx, qk);
        auto k = modules::SliceModule({2, 8, 8}).build(ctx, qk);
        auto values = modules::SliceModule({2, 1024, 512}).build(ctx, packed);
        auto v = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, values),
                                      TensorShape::from_dims({1, count, 8, 64}));
        TensorValue a;
        if (alignment) {
            // Cloning reads the frame-to-text posteriors of two trained heads.
            // Flash attention does not expose its softmax matrix.
            auto qh = heads.build(ctx, q), kh = heads.build(ctx, k);
            if (i == 3 || i == 5) {
                auto * scores = ggml_mul_mat(g, ggml_cont(g, kh.tensor), qh.tensor);
                auto * probs = ggml_soft_max_ext(g, scores, step.mask.tensor, 1.f / 8, 0.f);
                const int head = i == 3 ? 4 : 2;
                auto * selected = ggml_view_2d(g, probs, count, count, probs->nb[1], head * probs->nb[2]);
                auto & result = probabilities_[i == 3 ? 0 : 1];
                result = core::wrap_tensor(selected, TensorShape::from_dims({count, count}), GGML_TYPE_F32);
                ggml_set_output(probs);
                ggml_build_forward_expand(owner.graph(), selected);
                if (i == 5)
                    return;
            }
            a = modules::ScaledDotProductAttentionModule({64}).build(ctx, qh, kh, heads.build(ctx, v), step.mask);
            a = core::ensure_backend_addressable_layout(ctx, a);
        } else {
            auto update = [&](const TensorValue & cache, const TensorValue & values) {
                // Row indices address both CFG lanes in one flat cache, even
                // when attention reads only a short prefix.
                const auto capacity = cache_.cache_steps();
                const auto flat = core::reshape_tensor(ctx, cache, TensorShape::from_dims({1, 2 * capacity, 8, 64}));
                // Text + BOS is the identical causal prefix of both CFG lanes.
                // Write it to both histories before appending the voice prompt.
                auto updated = append.build_block(ctx, flat, values, step.rows);
                if (lane == 1)
                    updated = append.build_block(ctx, updated, values, step.positions);
                if (!paired)
                    return runtime::view_transformer_kv_cache_steps(ctx, updated, lane * capacity, context, 8, 64,
                                                                    "mini.prefill", GGML_TYPE_F16);
                auto result = core::reshape_tensor(ctx, updated, cache.shape);
                if (context < cache_.cache_steps())
                    result = modules::SliceModule({1, 0, context}).build(ctx, result);
                return result;
            };
            if (paired)
                q = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, q),
                    TensorShape::from_dims({2, count / 2, 8, 64}));
            k = update(cache_.key_tensor(i), k);
            v = update(cache_.value_tensor(i), v);
            a = attention.build(ctx, heads.build(ctx, q), heads.build(ctx, k), heads.build(ctx, v), step.mask);
        }
        a = core::reshape_tensor(ctx, a, x.shape);
        auto projected = modules::LinearModule({512, 512, false}).build(ctx, a, w.output);
        x.tensor = ggml_add(g, x.tensor, projected.tensor);
        auto branch = ffn.build(ctx, norm.build(ctx, x, w.before_ffn), w.ffn);
        x.tensor = ggml_add(g, x.tensor, branch.tensor);
        if (i == 8)
            x.tensor = ggml_add(g, start.tensor, ggml_scale(g, ggml_sub(g, x.tensor, start.tensor), weights_.gate));
    }
    if (paired && count == 4) {
        // Only the last token in each lane conditions the next prediction.
        auto * last = ggml_view_2d(g, x.tensor, 512, 2, 2 * x.tensor->nb[1], x.tensor->nb[1]);
        x = core::wrap_tensor(ggml_cont(g, last), TensorShape::from_dims({2, 512}), GGML_TYPE_F32);
    }
    step.output =
        modules::LinearModule({512, 128, false}).build(ctx, norm.build(ctx, x, weights_.norm), weights_.projection);
    ggml_set_output(step.output.tensor);
    ggml_build_forward_expand(owner.graph(step.id), step.output.tensor);
}

std::vector<float> Backbone::text_attention(const std::vector<int32_t> & ids, const std::vector<float> & frames) {
    const int n = frames.size() / 96, pieces = ids.size() - 1, first = ids.size() + 1;
    if (!alignment_ || align_.positions.shape.at(0) < first + n) {
        alignment_ = std::make_unique<core::PreparedGraph>(
            graph_.execution(), core::PreparedGraphConfig{"neutts_mini.alignment", 8 << 20, 4096});
        build(*alignment_, align_, first + n, first + n);
        alignment_->allocate();
    }
    const int width = align_.positions.shape.at(0);
    auto tokens = ids;
    tokens.resize(width);
    std::vector<int32_t> positions(width);
    std::iota(positions.begin(), positions.end(), 0);
    std::vector<float> mask(width * width, -INFINITY), offsets(width * 512), inputs(width * 96);
    for (int i = 0; i < width; ++i)
        std::fill_n(mask.data() + i * width, i + 1, 0.f);
    std::copy(weights_.bos.begin(), weights_.bos.end(), offsets.begin() + ids.size() * 512);
    std::transform(frames.begin(), frames.end(), inputs.begin() + first * 96,
                   [](float x) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)); });
    core::write_tensor_i32(align_.positions, positions);
    core::write_tensor_i32(align_.ids, tokens);
    core::write_tensor_f32(align_.frames, inputs);
    core::write_tensor_f32(align_.offsets, offsets);
    core::write_tensor_f32(align_.mask, mask);
    alignment_->compute();
    std::vector<float> out(n * pieces), rows(n * width);
    for (auto & head : probabilities_) {
        ggml_backend_tensor_get(head.tensor, rows.data(), first * width * sizeof(float), rows.size() * sizeof(float));
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < pieces; ++j)
                out[i * pieces + j] += .5f * rows[i * width + 1 + j];
    }
    return out;
}

// Prefill writes one sequence. Decode appends the same input to both CFG
// histories, whose positions diverge after the voice prompt.
void Backbone::run(const Step & step, const InputToken * tokens, int used) {
    const bool paired = step.mode == Mode::Decode;
    const int count = step.ids.shape.last_dim();
    const int width = paired ? count / 2 : count;
    const int context = step.mask.shape.last_dim();
    const auto & past = cache_.current_end_by_batch();
    int32_t ids[block_size]{}, positions[block_size], rows[block_size];
    float frames[block_size * 96];
    std::fill_n(frames, count * 96, 0.f);
    std::vector<float> offsets;
    if (!paired) offsets.resize(count * 512);
    mask_.assign(count * context, ggml_fp32_to_fp16(-INFINITY));
    for (int i = 0; i < count; ++i) {
        const int lane = paired ? i / width : (step.mode == Mode::Text ? 1 : 0);
        const int index = i % width;
        positions[i] = past[lane] + index;
        rows[i] = lane * cache_.cache_steps() + positions[i];
        std::fill_n(mask_.data() + i * context, positions[i] + 1, ggml_fp32_to_fp16(0.f));
        if (index >= used) continue;
        const auto & token = tokens[index];
        if (!paired && token.id == InputToken::bos)
            std::copy_n(weights_.bos.data(), 512, offsets.data() + i * 512);
        else if (token.frame)
            std::copy_n(token.frame, 96, frames + i * 96);
        else
            ids[i] = token.id;
    }
    core::write_tensor_i32(step.positions, positions, count);
    core::write_tensor_i32(step.rows, rows, count);
    core::write_tensor_i32(step.ids, ids, count);
    core::write_tensor_f32(step.frames, frames, count * 96);
    if (!paired) core::write_tensor_f32(step.offsets, offsets);
    ggml_backend_tensor_set(step.mask.tensor, mask_.data(), 0, mask_.size() * sizeof(ggml_fp16_t));
    graph_.compute(step.id);
}

void Backbone::prefill(int lane, const InputToken * tokens, int count, float * condition) {
    while (count > 0) {
        const auto past = cache_.current_end_by_batch()[lane], capacity = cache_.cache_steps();
        if (past + count > capacity)
            throw std::runtime_error("NeuTTS Mini context capacity exceeded");
        const bool short_view = capacity > short_context && past + short_block <= short_context;
        auto & group = short_view ? short_prefill_[lane] : prefill_[lane];
        auto & step = count == 1 ? group.single : count <= 4 ? group.few : group.bulk;
        const int width = step.ids.shape.last_dim();
        const int used = std::min(width, count);
        if (past + width > capacity)
            throw std::runtime_error("NeuTTS Mini prefill exceeds context capacity");
        run(step, tokens, used);
        cache_.advance_after_direct_append({used, lane == 1 ? used : 0});
        if (count == used)
            ggml_backend_tensor_get(step.output.tensor, condition, (used - 1) * 128 * sizeof(float),
                                    128 * sizeof(float));
        count -= used;
        tokens += used;
    }
}

void Backbone::decode(InputToken token, int forced_id, float * conditions) {
    const int width = forced_id >= 0 ? 2 : 1;
    const auto end = cache_.current_end() + width;
    const auto bucket = std::find_if(decode_.begin(), decode_.end(),
                                     [end](const auto & b) { return end <= b.context; });
    if (bucket == decode_.end())
        throw std::runtime_error("NeuTTS Mini context capacity exceeded");
    const auto & step = width == 2 ? bucket->with_boundary : bucket->single;
    const InputToken tokens[] = {token, {forced_id}};
    run(step, tokens, width);
    cache_.advance_after_direct_append(width);
    ggml_backend_tensor_get(step.output.tensor, conditions, 0, 256 * sizeof(float));
}

FlowHead::FlowHead(const core::ExecutionContext & execution, const assets::TensorSource & source)
    : weights_(execution, source), graph_(execution, {"mini.flow", 4 << 20, 4096, 1 << 16}) {
    using core::TensorShape;

    auto & ctx = graph_.build_context();
    ctx.elide_identity_reshapes = true;
    condition_ = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, 128}));
    noise_ = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, 96}));
    ggml_set_input(condition_.tensor);
    ggml_set_input(noise_.tensor);
    // Timesteps and their embedding weights never change between frames.
    // Evaluate them once with the same framework graph, not on every flow step.
    core::PreparedGraph times(execution, {"mini.flow.time", 1 << 20, 128});
    auto time_values = modules::TimestepEmbeddingModule({256, 512})
        .build(times.build_context(), weights_.times, weights_.time);
    ggml_build_forward_expand(times.graph(), time_values.tensor);
    times.allocate();
    times.compute();
    auto embedding = core::make_tensor(graph_.persistent_build_context(), GGML_TYPE_F32,
                                       TensorShape::from_dims({4, 512}));
    ggml_set_input(embedding.tensor);
    graph_.allocate_persistent();
    core::write_tensor_f32(embedding, core::read_tensor_f32(time_values.tensor));

    const modules::AddModule add(false, true);
    const modules::MulModule mul;
    const modules::SiluModule silu;
    auto z = modules::LinearModule({128, 512, true}).build(ctx, condition_, weights_.condition);
    auto c = silu.build(ctx, add.build(ctx, embedding, z));
    std::vector<TensorValue> modulation, scales;
    for (const auto & block : weights_.blocks) {
        auto values = modules::LinearModule({512, 1536, true}).build(ctx, c, block.modulation.projection);
        modulation.push_back(values);
        auto scale = modules::SliceModule({1, 512, 512}).build(ctx, values);
        scales.push_back(modules::ScaleBiasModule({1.f, 1.f})
            .build(ctx, core::ensure_backend_addressable_layout(ctx, scale)));
    }
    auto final_modulation = modules::LinearModule({512, 1024, true})
        .build(ctx, c, weights_.output.modulation.projection);
    auto final_scale = modules::SliceModule({1, 512, 512}).build(ctx, final_modulation);
    final_scale = modules::ScaleBiasModule({1.f, 1.f})
        .build(ctx, core::ensure_backend_addressable_layout(ctx, final_scale));
    auto x = noise_;
    const modules::LayerNormModule norm({512, 1e-6f, true, true});
    const modules::LayerNormModule final_norm({512, 1e-6f, false, false});
    for (int i = 0; i < 4; ++i) {
        auto h = modules::LinearModule({96, 512, true}).build(ctx, x, weights_.input);
        for (size_t j = 0; j < weights_.blocks.size(); ++j) {
            const auto & block = weights_.blocks[j];
            auto row = modules::SliceModule({0, i, 1}).build(ctx, modulation[j]);
            auto shift = modules::SliceModule({1, 0, 512}).build(ctx, row);
            auto scale = modules::SliceModule({0, i, 1}).build(ctx, scales[j]);
            auto gate = modules::SliceModule({1, 1024, 512}).build(ctx, row);
            auto normalized = norm.build(ctx, h, block.norm);
            auto hidden = add.build(ctx, mul.build(ctx, normalized, scale), shift);
            hidden = modules::LinearModule({512, 512, true}).build(ctx, hidden, block.fc1);
            hidden = modules::LinearModule({512, 512, true}).build(ctx, silu.build(ctx, hidden), block.fc2);
            h = add.build(ctx, h, mul.build(ctx, gate, hidden));
        }
        auto row = modules::SliceModule({0, i, 1}).build(ctx, final_modulation);
        auto shift = modules::SliceModule({1, 0, 512}).build(ctx, row);
        auto scale = modules::SliceModule({0, i, 1}).build(ctx, final_scale);
        auto normalized = final_norm.build(ctx, h, {});
        auto hidden = add.build(ctx, mul.build(ctx, normalized, scale), shift);
        auto velocity = modules::LinearModule({512, 96, true}).build(ctx, hidden, weights_.output.projection);
        x = add.build(ctx, x, modules::ScaleBiasModule({.25f, 0.f}).build(ctx, velocity));
    }
    frame_ = x;
    ggml_set_output(frame_.tensor);
    ggml_build_forward_expand(graph_.graph(), frame_.tensor);

    graph_.allocate();
}

void FlowHead::sample(const float * condition, const float * noise, float * frame) {
    core::write_tensor_f32(condition_, condition, 128);
    core::write_tensor_f32(noise_, noise, 96);
    graph_.compute();
    ggml_backend_tensor_get(frame_.tensor, frame, 0, 96 * sizeof(float));
}

namespace {
constexpr int event_base = 4012;
constexpr int frame = 0, eos = 1, start = 2, finish = 6, duration = 10;
constexpr int classes = 111;

// Integer 20 ms ticks avoid rounding at 80 ms frame boundaries.
struct Timing {
    enum class Phase { Waiting, Duration, Speaking, Gap, Trailing };
    Phase phase = Phase::Waiting;
    int next = 0;
    int onset = 0;
    std::vector<std::pair<double, double>> times;

    int allowed(int tick, int words, std::array<bool, classes> & mask) const {
        const int offset = next - tick;
        switch (phase) {
        case Phase::Waiting:
        case Phase::Speaking:
        case Phase::Trailing:
            if (offset >= 0 && offset < 4) {
                if (phase == Phase::Trailing)
                    return eos;
                return (phase == Phase::Waiting ? start : finish) + offset;
            }
            mask[frame] = true;
            break;
        case Phase::Duration:
            std::fill(mask.begin() + duration + (times.empty() ? 8 : 1), mask.end(), true);
            break;
        case Phase::Gap: {
            const bool last = static_cast<int>(times.size()) == words;
            for (int i = 1; i <= 100; ++i)
                mask[duration + i] = !last || (next + i) % 4 == 0;
            if (last)
                mask[eos] = offset == 0;
            else if (offset >= 0 && offset < 4)
                mask[start + offset] = true;
            break;
        }
        }
        return -1;
    }

    void advance(int id, int tick, int words) {
        if (id < finish) {
            onset = tick + id - start;
            phase = Phase::Duration;
        } else if (id < duration) {
            times.emplace_back(onset * .02, next * .02);
            phase = Phase::Gap;
        } else if (phase == Phase::Gap) {
            next += id - duration;
            phase = static_cast<int>(times.size()) == words ? Phase::Trailing : Phase::Waiting;
        } else {
            next = onset + id - duration;
            phase = Phase::Speaking;
        }
    }
};

// Mini uses independent mt19937_64 streams for polar Gaussian noise and
// exponential categorical draws. Forced timestamps still consume frame noise.
struct Draws {
    std::mt19937_64 gaussian, categorical;
    explicit Draws(uint64_t seed) : gaussian(seed), categorical(seed ^ 0x9e3779b97f4a7c15ULL) {}
    void noise(float * x) {
        for (int i = 0; i < 96; i += 2) {
            float a, b, r;
            do {
                a = static_cast<float>(gaussian()) * 0x1p-63f - 1;
                b = static_cast<float>(gaussian()) * 0x1p-63f - 1;
                r = a * a + b * b;
            } while (r == 0 || r > 1);
            float scale = std::sqrt(-2.f * std::log(r) / r);
            x[i] = (a * scale) * static_cast<float>(std::sqrt(.3));
            x[i + 1] = (b * scale) * static_cast<float>(std::sqrt(.3));
        }
    }
    int sample(const BackboneWeights & weights, const float * z, const std::array<bool, classes> & mask,
               int first = 0) {
        float best = -INFINITY;
        int result = -1;
        for (int i = first; i < classes; ++i) {
            float draw;
            do {
                draw = -std::log(1.f - static_cast<float>(categorical()) * 0x1p-64f);
            } while (draw == 0);
            if (!mask[i])
                continue;
            const float * row = weights.event_matrix.data() + 128 * i;
            const float score = std::inner_product(row, row + 128, z, weights.event_bias[i]) - std::log(draw);
            if (score > best) {
                best = score;
                result = i;
            }
        }
        if (result < 0)
            throw std::runtime_error("NeuTTS Mini: no valid timing event");
        return result;
    }
};
} // namespace

Generator::Generator(const core::ExecutionContext & e, const assets::TensorSource & source, const FrameSpace & space)
    : space_(space), weights_(e, source), backbone_(e, weights_, 2048), flow_(e, source) {}

std::vector<std::pair<double, double>> Generator::generate(const Prompt & prompt, const std::vector<int32_t> & events,
                                                           const std::vector<float> & reference,
                                                           uint64_t seed, const OnFrame & emit) try {
    Draws rng(seed);
    float conditions[256], z[128];
    auto * c = conditions;
    auto * v = c + 128;
    auto guide = [&] {
        for (int i = 0; i < 128; ++i)
            z[i] = c[i] + .3f * (c[i] - v[i]);
    };
    std::vector<InputToken> prefix;
    backbone_.prefill_text(prompt.ids, v);
    size_t end = events.size();
    while (end && (events[end - 1] < finish || events[end - 1] >= duration))
        --end;
    if (!end)
        throw std::runtime_error("NeuTTS Mini: missing final reference word boundary");
    int used = 0;
    for (size_t i = 0; i < end; ++i) {
        int id = events[i];
        if (id == -1)
            prefix.push_back({-1, reference.data() + 96 * used++});
        else
            prefix.push_back({event_base + id});
    }
    backbone_.prefill(0, prefix.data(), prefix.size(), c);
    guide();
    std::array<bool, classes> gaps;
    gaps.fill(true);
    int gap = rng.sample(weights_, z, gaps, duration) - duration;
    int begin = 4 * used + events[end - 1] - finish + gap;
    int kept = std::min(static_cast<int>(reference.size() / 96), begin / 4);
    std::vector<InputToken> suffix{{event_base + duration + gap}};
    for (int i = used; i < kept; ++i)
        suffix.push_back({-1, reference.data() + 96 * i});
    backbone_.prefill(0, suffix.data(), suffix.size(), c);
    Timing timing;
    const int leading_ticks = begin - 4 * kept;
    timing.next = leading_ticks;
    int frames = 0;
    for (int step = 0; step <= 4 * prompt.max_frames; ++step) {
        guide();
        float noise[96], sample[96];
        rng.noise(noise);
        std::array<bool, classes> mask{};
        int id = timing.allowed(4 * frames, prompt.words.size(), mask);
        if (id < 0)
            id = rng.sample(weights_, z, mask);
        if (id == eos)
            break;
        InputToken token{event_base + id};
        if (id == frame) {
            flow_.sample(z, noise, sample);
            emit(sample, leading_ticks);
            if (++frames == prompt.max_frames)
                break;
            token = {-1, sample};
        } else
            timing.advance(id, 4 * frames, prompt.words.size());
        // A forced timestamp needs no prediction. Append it in the same causal
        // graph, consuming its noise draw to keep the sampling stream aligned.
        const int forced = timing.allowed(4 * frames, prompt.words.size(), mask);
        if (forced >= 0) {
            if (forced == eos || ++step > 4 * prompt.max_frames)
                break;
            rng.noise(noise);
            timing.advance(forced, 4 * frames, prompt.words.size());
        }
        backbone_.decode(token, forced < 0 ? -1 : event_base + forced, conditions);
    }
    return timing.times;
} catch (...) {
    // A failed request cannot leave partially updated prefix state reusable.
    backbone_.reset();
    throw;
}

VoicePrompt Generator::align(const ReferenceText & text, std::vector<float> frames) {
    const int count = frames.size() / 512, words = text.piece_word.back() + 1, pieces = text.piece_word.size();
    if (words > count || pieces > count * 6)
        throw runtime::InvalidRequestError("Transcript too long for the reference recording");
    const auto scores = backbone_.text_attention(text.ids, space_.encode(frames));
    // Monotone Viterbi alignment with optional silence at either end.
    const int states = words + 2;
    std::vector<double> costs(states, -INFINITY), emission(states);
    std::vector<uint8_t> advanced(count * states);
    costs[0] = 0;
    for (int t = 0; t < count; ++t) {
        std::fill(emission.begin(), emission.end(), 0.);
        for (int j = 0; j < pieces; ++j)
            emission[1 + text.piece_word[j]] += scores[t * pieces + j];
        const auto mass = std::max(1e-9, std::accumulate(emission.begin(), emission.end(), 0.));
        for (int state = states - 1; state >= 0; --state) {
            const double previous = state ? costs[state - 1] : -INFINITY;
            advanced[t * states + state] = previous > costs[state];
            const double probability = state == 0 || state == states - 1 ? .02 : 1e-6 + emission[state] / mass;
            costs[state] = std::max(costs[state], previous) + std::log(probability);
        }
    }
    int state = costs.back() >= costs[words] ? words + 1 : words;
    std::vector<int> boundaries(words + 1, count);
    for (int t = count - 1; t >= 0; --t) {
        if (advanced[t * states + state])
            boundaries[--state] = t;
    }
    // Frame posteriors lag speech by about 110 ms. Snap shared boundaries to
    // the 20 ms event grid, retaining at least one tick for every word.
    const int limit = count * 4;
    int last = std::min(limit, boundaries.back() * 4 + 5);
    for (int i = words - 1; i >= 0; --i) {
        boundaries[i] = std::min(last - 1, boundaries[i] * 4 + 6);
        last = boundaries[i];
    }
    boundaries.back() = std::min(limit, boundaries.back() * 4 + 5);
    VoicePrompt voice{std::move(frames), {}};
    int next_frame = 0;
    auto mark = [&](int tick, int base) {
        while (next_frame < tick / 4) {
            voice.events.push_back(-1);
            ++next_frame;
        }
        voice.events.push_back(base + tick % 4);
    };
    for (int i = 0; i < words; ++i) {
        const int start = boundaries[i], end = std::min(start + 99, boundaries[i + 1]);
        mark(start, 2);
        voice.events.push_back(10 + end - start);
        mark(end, 6);
        const auto gap = (i + 1 == words ? limit : boundaries[i + 1]) - end;
        if (gap > 100)
            throw runtime::InvalidRequestError("NeuTTS Mini reference contains a pause longer than two seconds");
        if (gap)
            voice.events.push_back(10 + gap);
    }
    voice.events.insert(voice.events.end(), count - next_frame, -1);
    return voice;
}

} // namespace engine::models::neutts_mini
