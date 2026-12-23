#pragma once

#include "engine/framework/codecs/mimi_codec_runtime.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/structural_modules.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace engine::codecs::mimi {
using core::TensorShape;
using core::TensorValue;

// Representation binding is local to the owning graph metadata. Keep three
// independent projections, even when the package stores one packed QKV matrix.
inline modules::TransformerEncoderBlockWeights bind_layer(core::ModuleBuildContext & ctx,
    modules::TransformerEncoderBlockWeights w, int64_t hidden) {
    auto & a = w.self_attention;
    if (!a.q_weight.valid() || !a.k_weight.valid() || !a.v_weight.valid()) {
        if (!a.qkv_weight) throw std::invalid_argument("Mimi attention requires Q/K/V or packed QKV");
        core::validate_shape(*a.qkv_weight, TensorShape::from_dims({3 * hidden, hidden}), "Mimi QKV");
        auto * packed = a.qkv_weight->tensor;
        const size_t row = packed->nb[1];
        const auto shape = TensorShape::from_dims({hidden, hidden});
        if (!a.q_weight.valid()) a.q_weight = core::wrap_tensor(
            ggml_view_2d(ctx.ggml, packed, hidden, hidden, row, 0), shape, packed->type);
        if (!a.k_weight.valid()) a.k_weight = core::wrap_tensor(
            ggml_view_2d(ctx.ggml, packed, hidden, hidden, row, hidden * row), shape, packed->type);
        if (!a.v_weight.valid()) a.v_weight = core::wrap_tensor(
            ggml_view_2d(ctx.ggml, packed, hidden, hidden, row, 2 * hidden * row), shape, packed->type);
    }
    return w;
}

// Discrete Mimi uses a heads-first ring. Preserve physical slot order at
// wraparound since changing the softmax reduction order can change RVQ codes.
struct RingAttention {
    TensorValue positions, mask, slots;
    int64_t frames, capacity, end = 0;
    std::vector<int32_t> offsets, indices;
    std::vector<float> bias;
    std::vector<ggml_tensor *> updates;

    TensorValue build(core::PreparedGraph & graph, TensorValue x,
        const std::vector<modules::TransformerEncoderBlockWeights> & layers,
        int64_t heads, int64_t intermediate, int64_t context) {
        auto & ctx = graph.build_context();
        auto & state = graph.persistent_build_context();
        const auto hidden = x.shape.dims[1];
        frames = x.shape.dims[2];
        capacity = std::max<int64_t>(0, context - frames);
        offsets.resize(frames);
        indices.resize(frames);
        bias.resize(frames * (capacity + frames));
        positions = core::make_tensor(state, GGML_TYPE_I32, TensorShape::from_dims({frames}));
        mask = core::make_tensor(state, GGML_TYPE_F32, TensorShape::from_dims({1, 1, frames, capacity + frames}));
        if (capacity) slots = core::make_tensor(state, GGML_TYPE_I32, TensorShape::from_dims({frames}));
        const auto shape = TensorShape::from_dims({1, heads, capacity, hidden / heads});
        modules::StreamingTransformerEncoderBlockModule transformer({hidden, heads, intermediate, 1.e-5F,
            false, GGML_PREC_F32, GGML_PREC_F32, modules::AttentionPrefixCacheLayout::HeadsSequence});
        x = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, x);
        for (const auto & layer : layers) {
            std::optional<TensorValue> k, v;
            if (capacity) {
                k = core::make_tensor(state, GGML_TYPE_F32, shape);
                v = core::make_tensor(state, GGML_TYPE_F32, shape);
            }
            auto result = transformer.build(ctx, x, positions, layer, k, v, mask);
            x = result.output;
            if (capacity) {
                // SET_ROWS broadcasts the same frame indices over all heads.
                updates.push_back(ggml_set_rows(ctx.ggml, k->tensor, result.key.tensor, slots.tensor));
                updates.push_back(ggml_set_rows(ctx.ggml, v->tensor, result.value.tensor, slots.tensor));
            }
        }
        return modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, x);
    }

    void prepare() {
        if (end > std::numeric_limits<int32_t>::max() - frames)
            throw std::overflow_error("Mimi RoPE position exceeds I32 range");
        for (int64_t q = 0; q < frames; ++q) {
            offsets[q] = static_cast<int32_t>(end + q);
            if (capacity) indices[q] = offsets[q] % capacity;
            auto row = bias.begin() + q * (capacity + frames);
            std::fill_n(row, capacity + frames, -std::numeric_limits<float>::infinity());
            std::fill_n(row, std::min(capacity, end), 0.f);
            std::fill_n(row + capacity, q + 1, 0.f);
        }
        core::write_tensor_i32(positions, offsets);
        if (capacity) core::write_tensor_i32(slots, indices);
        core::write_tensor_f32(mask, bias);
    }
};
} // namespace engine::codecs::mimi
