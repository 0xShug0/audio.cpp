#include "engine/community_models/mt_sidon/attention.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/structural_modules.h"

#include <algorithm>

namespace engine::community_models::mt_sidon {

core::TensorValue build_blocked_attention(
    core::ModuleBuildContext & ctx, const modules::Wav2Vec2BertShiftedAttention & input) {
    const auto & q = input.query.shape.dims;
    const int64_t heads = q[1], frames = q[2], head_dim = q[3];
    const int64_t positions = input.relative.shape.dims[3];
    const auto attend = [&](int64_t start, int64_t rows) {
        const auto slice = [&](const core::TensorValue & tensor) {
            return rows == frames ? tensor : modules::SliceModule({2, start, rows}).build(ctx, tensor);
        };
        // Query rows [start, start+rows) attend to all keys. Only the span
        // [1-start-rows, frames-1-start] of relative distances is needed.
        const int64_t extended = frames + rows - 1;
        auto block = modules::TransposeModule({{0, 3, 2, 1}, 4}).build(ctx, slice(input.relative));
        block = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, block),
            core::TensorShape::from_dims({positions, rows * heads}));
        const auto ids = rows == frames ? input.distance_ids :
            modules::SliceModule({0, frames - start - rows, extended}).build(ctx, input.distance_ids);
        auto bias = modules::EmbeddingModule({positions, rows * heads}).build(ctx, ids, block);
        if (input.flash)
            bias = core::wrap_tensor(ggml_cast(ctx.ggml, bias.tensor, GGML_TYPE_F16), bias.shape, GGML_TYPE_F16);
        bias = core::reshape_tensor(ctx, bias, core::TensorShape::from_dims({extended, rows, heads}));
        bias = modules::TransposeModule({{1, 0, 2, 3}, 3}).build(ctx, bias);
        bias = core::ensure_backend_addressable_layout(ctx, bias);
        // Local query i and key k select extended[rows - 1 + k - i, i].
        const size_t stride = heads * ggml_type_size(bias.type);
        auto * diagonal = ggml_view_3d(ctx.ggml, bias.tensor, heads, frames, rows,
            stride, (extended - 1) * stride, (rows - 1) * stride);
        bias = core::wrap_tensor(diagonal, core::TensorShape::from_dims({rows, frames, heads}), bias.type);
        bias = modules::TransposeModule({{2, 0, 1, 3}, 3}).build(ctx, bias);
        bias = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, bias),
            core::TensorShape::from_dims({1, heads, rows, frames}));
        auto out = modules::ScaledDotProductAttentionModule({head_dim, input.flash
            ? modules::ScaledDotProductAttentionLowering::Flash
            : modules::ScaledDotProductAttentionLowering::Explicit}).build(ctx, slice(input.query), input.key, input.value, bias);
        return core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, out),
            core::TensorShape::from_dims({1, rows, heads * head_dim}));
    };
    int64_t step = std::min<int64_t>(frames, 768);
    // Avoid tiny tails that switch CUDA to a vector kernel with different rounding.
    if (frames % step && frames % step < 64) {
        const int64_t blocks = (frames - 1) / step + 1;
        step = (frames - 1) / blocks + 1;
    }
    auto out = attend(0, step);
    for (int64_t start = step; start < frames; start += step) {
        auto next = attend(start, std::min(step, frames - start));
        out = modules::ConcatModule({1}).build(ctx, out, next);
    }
    return out;
}

} // namespace engine::community_models::mt_sidon
